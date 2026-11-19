#!/usr/bin/env python3
"""XYZ, CSV, cache writers.

Open Babel (used only for hydrogen addition) is imported *lazily* so that
``import scrape_pdb`` and the whole EXAFS extraction path work without it. It is
only required when ``add_hydrogens=True`` (DFT preparation), which pulls in the
optional ``dft`` extra.
"""

from __future__ import annotations

from pathlib import Path
import csv
import json
from typing import Optional
import os
import tempfile

from .models import Atom
from .constants import (
    CLUSTERS_CSV_FIELDS,
    ALTLOC_REPORT_FIELDS,
    STANDARD_AMINO_ACIDS,
    BACKBONE_ATOMS,
    BACKBONE_DROP_ATOMS,
    DEFAULT_COORDINATION_CUTOFF,
)
from .config import PipelineConfig

import logging

logger = logging.getLogger("pipeline.writer")


def _import_ob():
    """Import Open Babel on demand, with a clear message if it is missing."""
    try:
        from openbabel import openbabel as ob
    except ImportError as e:  # pragma: no cover - exercised only without the dft extra
        raise ImportError(
            "Open Babel is required for hydrogen addition (add_hydrogens=True). "
            "Install the optional dependency, e.g. `pip install scrape-pdb[dft]`."
        ) from e
    return ob


def backbone_rule_string(coordination_cutoff: float = DEFAULT_COORDINATION_CUTOFF) -> str:
    """The provenance string describing the active drop_backbone rule (P1.11)."""
    return (f"drop_N_C_O_OXT_keep_CA; "
            f"keep_full_backbone_if_coordinating<={coordination_cutoff:.1f}A")


def _residues_keeping_full_backbone(
    atoms: list[Atom], target: str, coordination_cutoff: float
) -> set[tuple[str, str, str]]:
    """``residue_id`` of every standard amino-acid residue that has ANY backbone
    atom (N/CA/C/O/OXT) within ``coordination_cutoff`` of an absorber-element atom.

    Such residues keep their ENTIRE backbone (maintainer: coordinating backbone atoms
    "shouldn't happen, but if they do, include the whole residue"). The absorber
    atoms are every atom whose element matches ``target`` (so a polynuclear crop
    tests against all its absorbers, and the site's own centre is included).
    """
    tgt = (target or "").strip().upper()
    absorbers = [a for a in atoms if (a.element or "").strip().upper() == tgt]
    if not absorbers:
        return set()
    c2 = coordination_cutoff * coordination_cutoff
    keep: set[tuple[str, str, str]] = set()
    for a in atoms:
        if (a.resname or "").upper() not in STANDARD_AMINO_ACIDS:
            continue
        if a.residue_id in keep:
            continue
        if (a.atom_name or "").strip().upper() not in BACKBONE_ATOMS:
            continue
        for ab in absorbers:
            if ab.serial == a.serial:
                continue
            dx, dy, dz = a.x - ab.x, a.y - ab.y, a.z - ab.z
            if dx * dx + dy * dy + dz * dz <= c2:
                keep.add(a.residue_id)
                break
    return keep


def _should_drop_backbone_atom(
    atom: Atom, keep_full: set[tuple[str, str, str]]
) -> bool:
    """P1.11 rule: drop backbone N/C/O/OXT of a standard amino-acid residue unless
    that residue coordinates the absorber (``keep_full``). Cα is never dropped, and
    non-standard residues (ligands, waters, modified residues, metals) are untouched.
    """
    if (atom.resname or "").upper() not in STANDARD_AMINO_ACIDS:
        return False
    if atom.residue_id in keep_full:
        return False
    return (atom.atom_name or "").strip().upper() in BACKBONE_DROP_ATOMS


def _filter_backbone_atoms(
    atoms: list[Atom], target: str, coordination_cutoff: float
) -> list[Atom]:
    """Apply the P1.11 backbone-drop rule to ``atoms`` (order preserved)."""
    keep_full = _residues_keeping_full_backbone(atoms, target, coordination_cutoff)
    return [a for a in atoms if not _should_drop_backbone_atom(a, keep_full)]


def ordered_atoms_for_xyz(
    atoms: list[Atom],
    origin_atom: Atom,
    *,
    absorber_first: bool,
    drop_backbone: bool,
    target: str,
    coordination_cutoff: float = DEFAULT_COORDINATION_CUTOFF,
) -> list[Atom]:
    """The exact atom list (order + membership) that :func:`render_xyz_text` writes,
    BEFORE any hydrogen addition. Shared so ``atoms_meta`` (P1.12) indexes the written
    xyz line-for-line."""
    ordered = list(atoms)
    if absorber_first:
        rest = [a for a in ordered if a.serial != origin_atom.serial]
        head = [a for a in ordered if a.serial == origin_atom.serial]
        ordered = head + rest
    if drop_backbone:
        ordered = _filter_backbone_atoms(ordered, target, coordination_cutoff)
    return ordered


def atoms_meta_for(ordered_atoms: list[Atom]) -> list[dict]:
    """Per-atom annotations (P1.12), 0-based into the written xyz (post-drop, before
    hydrogens); same length and order as ``ordered_atoms``."""
    return [
        {
            "index": i,
            "resname": a.resname,
            "resseq": a.resseq,
            "chain": a.chain,
            "atom_name": a.atom_name,
            "altloc": a.altloc,
            "is_hetero": a.record == "HETATM",
        }
        for i, a in enumerate(ordered_atoms)
    ]


def _normalize_element_symbol(symbol: str) -> str:
    """Normalize element symbols to proper case (e.g., "ZN" -> "Zn")."""
    if not symbol:
        return symbol
    if len(symbol) == 1:
        return symbol.upper()
    return symbol[0].upper() + symbol[1:].lower()


def render_xyz_text(
    atoms: list[Atom],
    origin_atom: Atom,
    *,
    pdb_id: str,
    cluster_index: int,
    target: str,
    cutoff: float,
    origin_kind: str,
    centroid_pt: tuple[float, float, float],
    resolution_angs: Optional[float] = None,
    extra_comment: str = "",
    drop_backbone: bool = True,
    titlecase: bool = False,
    absorber_first: bool = False,
    coordination_cutoff: float = DEFAULT_COORDINATION_CUTOFF,
) -> str:
    """Build XYZ text with coordinates translated so ``origin_atom`` sits at (0,0,0).

    This is the pure, side-effect-free core shared by the CLI writer and the
    library API.

    - ``drop_backbone``  : drop backbone N/C/O/OXT of every standard amino-acid
                           residue (Cα always kept), EXCEPT a residue that has a
                           backbone atom within ``coordination_cutoff`` of an
                           absorber-element atom — it keeps its full backbone (P1.11).
    - ``coordination_cutoff`` : the Å threshold for the "keeps full backbone" rule.
    - ``titlecase``      : write "Zn" rather than "ZN" (library convention;
                           CLI keeps raw uppercase for byte-compatible output).
    - ``absorber_first`` : put ``origin_atom`` on the first atom line (library
                           convention; CLI keeps original selection order).

    Hydrogen addition is NOT done here — it is a separate on-disk step.
    """
    ox, oy, oz = origin_atom.coord

    ordered = ordered_atoms_for_xyz(
        atoms, origin_atom, absorber_first=absorber_first, drop_backbone=drop_backbone,
        target=target, coordination_cutoff=coordination_cutoff,
    )

    translated = [(a.element, a.x - ox, a.y - oy, a.z - oz, a) for a in ordered]

    res_str = f"{resolution_angs:.2f}" if isinstance(resolution_angs, (int, float)) else "NA"
    comment = (
        f"PDB={pdb_id} CLUSTER={cluster_index} TARGET={target} CUTOFF={cutoff:.3f} "
        f"ORIGIN={origin_kind} CENTROID=({centroid_pt[0]:.3f},{centroid_pt[1]:.3f},{centroid_pt[2]:.3f}) "
        f"RESOLUTION_A={res_str}"
    )
    if extra_comment:
        comment += " " + extra_comment.strip()

    lines = [f"{len(translated)}", comment]
    for elm, x, y, z, a in translated:
        sym = _normalize_element_symbol(elm) if titlecase else elm
        resseq_icode = f"{a.resseq}{a.icode}".strip()
        meta = f"RES={a.resname} CHAIN={a.chain} RESSEQ={resseq_icode} ATOM={a.atom_name} REC={a.record}"
        lines.append(f"{sym:2s}  {x: .6f}  {y: .6f}  {z: .6f}  # {meta}")
    return "\n".join(lines) + "\n"


def _assign_implicit_h_counts(mol) -> None:
    """Approximate implicit H counts based on typical valence for common elements."""
    ob = _import_ob()
    typical_valence = {
        1: 1,   # H
        6: 4,   # C
        7: 3,   # N
        8: 2,   # O
        9: 1,   # F
        15: 3,  # P
        16: 2,  # S
        17: 1,  # Cl
        35: 1,  # Br
        53: 1,  # I
    }

    for atom in ob.OBMolAtomIter(mol):
        atomic_num = atom.GetAtomicNum()
        if atomic_num in typical_valence:
            explicit_valence = atom.GetExplicitValence()
            needed = max(0, typical_valence[atomic_num] - explicit_valence)
            atom.SetImplicitHCount(needed)


def _parse_comment_fields(comment: str) -> dict[str, str]:
    """Parse key=value fields from the comment portion."""
    fields: dict[str, str] = {}
    for part in comment.split():
        if "=" in part:
            key, value = part.split("=", 1)
            fields[key.strip()] = value.strip()
    return fields


def _extract_atom_meta_from_xyz(lines: list[str], atom_count: int) -> list[dict[str, str]]:
    """Extract per-atom metadata from XYZ trailing comments (first atom_count atoms)."""
    meta: list[dict[str, str]] = []
    for line in lines[2:2 + atom_count]:
        if "#" not in line:
            meta.append({})
            continue
        _, comment = line.split("#", 1)
        meta.append(_parse_comment_fields(comment))
    return meta


def _apply_residue_h_overrides(mol, meta: list[dict[str, str]]) -> None:
    """Override implicit H counts for specific residue/atom cases (HIS/CYS)."""
    ob = _import_ob()
    metal_atomic_nums = {12, 20, 22, 23, 24, 25, 26, 27, 28, 29, 30, 33, 34, 35, 42, 44, 47, 48, 50, 52, 53}

    for idx, atom in enumerate(ob.OBMolAtomIter(mol)):
        if idx >= len(meta):
            break
        fields = meta[idx]
        res = (fields.get("RES") or "").upper()
        atom_name = (fields.get("ATOM") or "").upper()

        if res == "HIS" and atom.GetAtomicNum() == 7 and atom_name in {"ND1", "NE2"}:
            bonded_to_metal = any(
                nbr.GetAtomicNum() in metal_atomic_nums
                for nbr in ob.OBAtomAtomIter(atom)
            )
            coord_flag = fields.get("COORD") == "1"
            atom.SetImplicitHCount(0 if bonded_to_metal or coord_flag else 1)
            continue

        if res == "CYS" and atom.GetAtomicNum() == 16 and atom_name == "SG":
            bonded_to_metal = any(
                nbr.GetAtomicNum() in metal_atomic_nums
                for nbr in ob.OBAtomAtomIter(atom)
            )
            coord_flag = fields.get("COORD") == "1"
            if bonded_to_metal or coord_flag:
                atom.SetImplicitHCount(0)


def _write_normalized_xyz(input_path: Path) -> Path:
    """Write a temporary XYZ with normalized element symbols for Open Babel."""
    lines = input_path.read_text().splitlines()
    if len(lines) < 3:
        raise ValueError("XYZ file is too short")

    header = lines[:2]
    body = lines[2:]

    normalized_body = []
    for line in body:
        stripped = line.strip()
        if not stripped:
            normalized_body.append(line)
            continue
        parts = stripped.split()
        if len(parts) < 4:
            normalized_body.append(line)
            continue
        parts[0] = _normalize_element_symbol(parts[0])
        normalized_body.append(" ".join(parts))

    tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".xyz")
    tmp_path = Path(tmp.name)
    tmp.close()
    tmp_path.write_text("\n".join(header + normalized_body) + "\n")
    return tmp_path


def _append_hydrogens_in_place(xyz_path: Path) -> None:
    """Append Open Babel-added hydrogens to an XYZ file and update atom count.

    If Open Babel is not installed (core-only install), this logs a warning and
    leaves the file unchanged rather than raising, so the CLI still runs.
    """
    temp_path = None
    try:
        ob = _import_ob()
        lines = xyz_path.read_text().splitlines()
        if len(lines) < 2:
            return

        try:
            original_count = int(lines[0].strip())
        except ValueError:
            return

        meta = _extract_atom_meta_from_xyz(lines, original_count)

        temp_path = _write_normalized_xyz(xyz_path)

        conv = ob.OBConversion()
        conv.SetInFormat("xyz")
        conv.SetOutFormat("xyz")

        mol = ob.OBMol()
        if not conv.ReadFile(mol, str(temp_path)):
            logger.warning("[!] Open Babel could not read %s", xyz_path)
            return

        mol.ConnectTheDots()
        mol.PerceiveBondOrders()
        _assign_implicit_h_counts(mol)
        _apply_residue_h_overrides(mol, meta)
        mol.AddHydrogens()

        h_lines = []
        for atom in ob.OBMolAtomIter(mol):
            if atom.GetAtomicNum() != 1:
                continue
            x, y, z = atom.GetX(), atom.GetY(), atom.GetZ()
            h_lines.append(f"H  {x: .6f}  {y: .6f}  {z: .6f}")

        if not h_lines:
            return

        lines[0] = str(original_count + len(h_lines))
        xyz_path.write_text("\n".join(lines + h_lines) + "\n")
    except Exception as e:
        logger.warning("[!] Failed to append hydrogens for %s: %s", xyz_path, e)
    finally:
        if temp_path and temp_path.exists():
            temp_path.unlink(missing_ok=True)


def append_hydrogens_to_text(xyz_text: str) -> tuple[str, bool]:
    """Add Open Babel hydrogens to XYZ *text*, returning (new_text, added?).

    Pure-ish helper for the library: writes the text to a temp file, runs the
    same H-addition used by the CLI, reads it back, and cleans up. Returns the
    original text with ``added=False`` if Open Babel added nothing.
    """
    tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".xyz")
    tmp_path = Path(tmp.name)
    tmp.close()
    try:
        tmp_path.write_text(xyz_text)
        try:
            before = int(xyz_text.splitlines()[0].strip())
        except (ValueError, IndexError):
            before = -1
        _append_hydrogens_in_place(tmp_path)
        new_text = tmp_path.read_text()
        try:
            after = int(new_text.splitlines()[0].strip())
        except (ValueError, IndexError):
            after = before
        return new_text, (after > before)
    finally:
        tmp_path.unlink(missing_ok=True)


def write_xyz(path: str,
              pdb_id: str,
              cluster_index: int,
              target: str,
              cutoff: float,
              origin_kind: str,
              centroid_pt: tuple[float, float, float],
              atoms: list[Atom],
              origin_atom: Atom,
              resolution_angs: Optional[float] = None,
              extra_comment: str = "",
              add_hydrogens: bool = True) -> None:
    """Write XYZ with origin translated to ``origin_atom``.

    The CLI path: raw uppercase symbols, original atom order, and Open Babel
    hydrogens appended. Backbone dropping follows the P1.11 rule (drop N/C/O/OXT of
    every standard amino-acid residue, keep Cα, keep a coordinating residue's full
    backbone) at the default ``coordination_cutoff`` (3.0 Å), matching the library.
    Pass ``add_hydrogens=False`` to skip the Open Babel step.
    """
    text = render_xyz_text(
        atoms,
        origin_atom,
        pdb_id=pdb_id,
        cluster_index=cluster_index,
        target=target,
        cutoff=cutoff,
        origin_kind=origin_kind,
        centroid_pt=centroid_pt,
        resolution_angs=resolution_angs,
        extra_comment=extra_comment,
        drop_backbone=True,
        titlecase=False,
        absorber_first=False,
    )

    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        f.write(text)

    if add_hydrogens:
        _append_hydrogens_in_place(Path(path))

def ensure_csv_headers(config: PipelineConfig):
    # Ensure output directory exists and clusters CSV has header row
    Path(config.output_dir).mkdir(parents=True, exist_ok=True)
    clusters_path = config.clusters_csv
    if not clusters_path.is_file():
        with open(clusters_path, "w", newline="") as csvfile:
            w = csv.writer(csvfile)
            w.writerow(CLUSTERS_CSV_FIELDS)

def write_clusters_csv_row(row: list, config: PipelineConfig):
    ensure_csv_headers(config)
    clusters_path = config.clusters_csv
    with open(clusters_path, "a", newline="") as csvfile:
        w = csv.writer(csvfile)
        w.writerow(row)

def write_altloc_report_header(config: PipelineConfig):
    altloc_path = config.altloc_report
    Path(altloc_path.parent).mkdir(parents=True, exist_ok=True)
    if not altloc_path.is_file():
        with open(altloc_path, "w", newline="") as csvfile:
            writer = csv.writer(csvfile)
            writer.writerow(ALTLOC_REPORT_FIELDS)

def append_altloc_rows(rows: list[list], config: PipelineConfig):
    if not rows:
        return
    altloc_path = config.altloc_report
    with open(altloc_path, "a", newline="") as csvfile:
        writer = csv.writer(csvfile)
        writer.writerows(rows)

def append_cache(runs: list[dict], config: PipelineConfig):
    try:
        if os.path.isfile(config.cache):
            with open(config.cache, "r") as f:
                prev = json.load(f)
        else:
            prev = {}
        prev_runs = prev.get("runs", [])
        prev_runs.extend(runs)
        with open(config.cache, "w") as f:
            json.dump({"runs": prev_runs}, f, indent=2)
        logger.info(f"[+] Updated cache: {config.cache}")
    except Exception as e:
        logger.info(f"[!] Failed to update cache: {e}")
