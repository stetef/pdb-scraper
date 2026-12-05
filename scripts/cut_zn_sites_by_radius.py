#!/usr/bin/env python3
"""Cut Zn sites into coordinating-only and radius-R cluster models with
template-placed hydrogens (no Open Babel bond perception).

Cut rules
---------
- A residue is selected if ANY of its heavy atoms is within R of the Zn
  (``coord`` mode: if it has an N/O/S donor within ``--coord-max`` of the Zn).
- A selected amino acid keeps its side chain + CA; backbone N/C/O/OXT dropped.
- If two selected residues are peptide-bonded neighbours (C(i)-N(i+1)), the
  peptide unit C(i), O(i), N(i+1) is kept as well.
- Waters / other HETATM residues are kept whole.
- Every bond cut at a kept atom is capped with an H along the original bond
  vector (C-H 1.09, N-H 1.01 A).

Hydrogens
---------
Placed geometrically from residue templates (pH ~7: Lys/Arg protonated,
Asp/Glu deprotonated, His neutral, Zn-bound Cys thiolate, Zn-bound His N
unprotonated) using the FULL protein as context. Rotatable H (CH3, NH3+, OH,
SH, water) and the tautomer of non-coordinating His are chosen by scanning
against clashes / H-bond acceptors. Every H in the written model is then checked
for overlaps against the cut model.
"""

from __future__ import annotations

import argparse
import csv
import math
import re
import sys
import tempfile
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from scrape_pdb.constants import WATER_RESIDUES  # noqa: E402
from scrape_pdb.parser import collapse_altloc, load_atoms_auto  # noqa: E402

COV = {"H": 0.31, "C": 0.76, "N": 0.71, "O": 0.66, "S": 1.05}
XH = {"C": 1.09, "N": 1.01, "O": 0.96, "S": 1.34}
Z = {"H": 1, "C": 6, "N": 7, "O": 8, "S": 16, "ZN": 30}
BACKBONE = {"N", "C", "O", "OXT"}
TETRA = math.radians(109.47)

# Heavy-atom H counts (side chains; backbone handled separately).
H_COUNT = {
    "ALA": {"CB": 3},
    "ARG": {"CB": 2, "CG": 2, "CD": 2, "NE": 1, "NH1": 2, "NH2": 2},
    "ASN": {"CB": 2, "ND2": 2},
    "ASP": {"CB": 2},
    "CYS": {"CB": 2, "SG": 1},
    "GLN": {"CB": 2, "CG": 2, "NE2": 2},
    "GLU": {"CB": 2, "CG": 2},
    "GLY": {},
    "HIS": {"CB": 2, "CD2": 1, "CE1": 1},
    "ILE": {"CB": 1, "CG1": 2, "CG2": 3, "CD1": 3},
    "LEU": {"CB": 2, "CG": 1, "CD1": 3, "CD2": 3},
    "LYS": {"CB": 2, "CG": 2, "CD": 2, "CE": 2, "NZ": 3},
    "MET": {"CB": 2, "CG": 2, "CE": 3},
    "PHE": {"CB": 2, "CD1": 1, "CD2": 1, "CE1": 1, "CE2": 1, "CZ": 1},
    "PRO": {"CB": 2, "CG": 2, "CD": 2},
    "SER": {"CB": 2, "OG": 1},
    "THR": {"CB": 1, "OG1": 1, "CG2": 3},
    "TRP": {"CB": 2, "CD1": 1, "NE1": 1, "CE3": 1, "CZ2": 1, "CZ3": 1, "CH2": 1},
    "TYR": {"CB": 2, "CD1": 1, "CD2": 1, "CE1": 1, "CE2": 1, "OH": 1},
    "VAL": {"CB": 1, "CG1": 3, "CG2": 3},
}
SP2 = {
    "ARG": {"NE", "CZ", "NH1", "NH2"},
    "ASN": {"CG", "OD1", "ND2"},
    "ASP": {"CG", "OD1", "OD2"},
    "GLN": {"CD", "OE1", "NE2"},
    "GLU": {"CD", "OE1", "OE2"},
    "HIS": {"CG", "ND1", "CD2", "CE1", "NE2"},
    "PHE": {"CG", "CD1", "CD2", "CE1", "CE2", "CZ"},
    "TRP": {"CG", "CD1", "CD2", "NE1", "CE2", "CE3", "CZ2", "CZ3", "CH2"},
    "TYR": {"CG", "CD1", "CD2", "CE1", "CE2", "CZ"},
}
CHARGE = {"ASP": -1, "GLU": -1, "LYS": +1, "ARG": +1}


@dataclass
class HAtom:
    pos: np.ndarray
    parent: int          # index into Structure.atoms
    kind: str            # "template" | "cap"
    replaces: str = ""   # for caps: name of the cut-away heavy atom
    rotor: bool = False


@dataclass
class Structure:
    atoms: list                       # heavy atoms (scrape_pdb Atom)
    xyz: np.ndarray
    nbrs: dict                        # idx -> set(idx), covalent heavy-atom graph
    residues: list                    # list of list[idx], file order
    res_of: dict = field(default_factory=dict)

    def el(self, i: int) -> str:
        return self.atoms[i].element.strip().upper()


def _el(a) -> str:
    return a.element.strip().upper()


def build_structure(pdb_path: str) -> Structure:
    raw = load_atoms_auto(pdb_path, first_model_only=True)
    atoms = [a for a in collapse_altloc(raw, policy="prefer_blank_or_A") if _el(a) not in ("H", "D")]
    xyz = np.array([a.coord for a in atoms], dtype=float)

    residues: list[list[int]] = []
    res_of: dict[int, int] = {}
    last = None
    for i, a in enumerate(atoms):
        key = (a.chain, a.resseq, a.icode, a.resname)
        if key != last:
            residues.append([])
            last = key
        residues[-1].append(i)
        res_of[i] = len(residues) - 1

    nbrs: dict[int, set] = defaultdict(set)

    def maybe_bond(i: int, j: int) -> None:
        ei, ej = _el(atoms[i]), _el(atoms[j])
        if ei not in COV or ej not in COV:
            return
        if np.linalg.norm(xyz[i] - xyz[j]) < COV[ei] + COV[ej] + 0.4:
            nbrs[i].add(j)
            nbrs[j].add(i)

    for res in residues:
        for p, i in enumerate(res):
            for j in res[p + 1:]:
                maybe_bond(i, j)
    names = [{atoms[i].atom_name: i for i in res} for res in residues]
    for r in range(len(residues) - 1):
        c, n = names[r].get("C"), names[r + 1].get("N")
        if c is not None and n is not None:
            maybe_bond(c, n)
    sgs = [i for i, a in enumerate(atoms) if a.atom_name == "SG"]
    for p, i in enumerate(sgs):
        for j in sgs[p + 1:]:
            maybe_bond(i, j)
    return Structure(atoms=atoms, xyz=xyz, nbrs=nbrs, residues=residues, res_of=res_of)


# ---------------------------------------------------------------- geometry

def _unit(v: np.ndarray) -> np.ndarray:
    return v / np.linalg.norm(v)


def nerf(a: np.ndarray, b: np.ndarray, c: np.ndarray, bl: float, ang: float, tors: float) -> np.ndarray:
    """Place D bonded to C with |CD|=bl, angle B-C-D=ang, torsion A-B-C-D=tors."""
    bc = _unit(c - b)
    n = _unit(np.cross(b - a, bc))
    m = np.cross(n, bc)
    d = np.array([-bl * math.cos(ang), bl * math.sin(ang) * math.cos(tors), bl * math.sin(ang) * math.sin(tors)])
    return c + d[0] * bc + d[1] * m + d[2] * n


# ---------------------------------------------------------------- site cuts

def zn_indices(s: Structure) -> list[int]:
    return [i for i, a in enumerate(s.atoms) if _el(a) == "ZN"]


def coordinating_atoms(s: Structure, zn: int, cmax: float) -> set[int]:
    d = np.linalg.norm(s.xyz - s.xyz[zn], axis=1)
    return {i for i in range(len(s.atoms)) if i != zn and s.el(i) in ("N", "O", "S") and d[i] <= cmax}


def select_residues(s: Structure, zn: int, mode: str, radius: float, cmax: float) -> list[int]:
    d = np.linalg.norm(s.xyz - s.xyz[zn], axis=1)
    if mode == "coord":
        hit = {s.res_of[i] for i in coordinating_atoms(s, zn, cmax)}
    else:
        hit = {s.res_of[i] for i in range(len(s.atoms)) if i != zn and d[i] <= radius}
    hit.discard(s.res_of[zn])
    return sorted(hit)


def kept_atoms(
    s: Structure, zn: int, res_sel: list[int],
    full_bb: frozenset = frozenset(), bb_only: frozenset = frozenset(),
    n_cap: frozenset = frozenset(),
) -> tuple[set[int], list[tuple[int, int]]]:
    """Side chain + CA of each selected residue, plus peptide units between
    selected neighbours. Residues in ``full_bb`` also keep N/C/O; residues in
    ``bb_only`` keep only N/CA/C/O (no side chain); residues in ``n_cap`` keep
    only N/CA, i.e. an N-methylamide cap on the preceding residue's C=O."""
    keep = {zn}
    sel = set(res_sel)
    for r in res_sel:
        for i in s.residues[r]:
            a = s.atoms[i]
            if r in n_cap and a.atom_name not in ("N", "CA"):
                continue
            if a.resname in H_COUNT:
                is_bb = a.atom_name in BACKBONE or a.atom_name == "CA"
                if r in bb_only and not is_bb:
                    continue
                if a.atom_name in BACKBONE and r not in full_bb and r not in bb_only:
                    continue
            keep.add(i)
    peptides = []
    for r in res_sel:
        if r + 1 not in sel:
            continue
        nm0 = {s.atoms[i].atom_name: i for i in s.residues[r]}
        nm1 = {s.atoms[i].atom_name: i for i in s.residues[r + 1]}
        c, o, n = nm0.get("C"), nm0.get("O"), nm1.get("N")
        if c is not None and n is not None and n in s.nbrs[c]:
            keep.update(x for x in (c, o, n) if x is not None)
            peptides.append((r, r + 1))
    return keep, peptides


# ---------------------------------------------------------------- hydrogens

class HPlacer:
    def __init__(self, s: Structure, zn_all: list[int], coord: set[int]):
        self.s = s
        self.zn_all = zn_all
        self.coord = coord  # all metal-bound donor atoms in the structure
        heavy = [i for i in range(len(s.atoms)) if s.el(i) in COV]
        self.heavy = np.array(heavy)
        self.acceptor = np.array([self._is_acceptor(i) for i in heavy])

    def _is_acceptor(self, i: int) -> bool:
        a, e = self.s.atoms[i], self.s.el(i)
        if e == "O":
            return True
        if e == "S":
            return i in self.coord  # thiolate
        if e == "N" and a.resname == "HIS" and a.atom_name in ("ND1", "NE2"):
            return i not in self.coord
        return False

    def n_h(self, i: int, his_h: dict) -> int:
        a = self.s.atoms[i]
        if a.resname in WATER_RESIDUES:
            return 2
        if a.resname not in H_COUNT:
            raise NotImplementedError(f"no H template for {a.resname} {a.atom_name}")
        if a.atom_name == "N":
            return 0 if a.resname == "PRO" else 1
        if a.atom_name == "CA":
            return 2 if a.resname == "GLY" else 1
        if a.resname == "HIS" and a.atom_name in ("ND1", "NE2"):
            return 1 if his_h.get(self.s.res_of[i]) == a.atom_name else 0
        if a.resname == "CYS" and a.atom_name == "SG":
            if i in self.coord or any(self.s.atoms[j].atom_name == "SG" for j in self.s.nbrs[i]):
                return 0
        return H_COUNT[a.resname].get(a.atom_name, 0)

    def is_sp2(self, i: int) -> bool:
        a = self.s.atoms[i]
        if a.atom_name in ("N", "C", "O"):
            return True
        return a.atom_name in SP2.get(a.resname, set())

    def score(self, hs: list[np.ndarray], parent: int, placed: list[HAtom]) -> float:
        s = self.s
        x = s.xyz[parent]
        polar = s.el(parent) in ("N", "O", "S")
        excl = {parent} | s.nbrs[parent]
        for j in list(s.nbrs[parent]):
            excl |= s.nbrs[j]
        near = self.heavy[np.linalg.norm(s.xyz[self.heavy] - x, axis=1) < 6.0]
        tot = 0.0
        for h in hs:
            for j in near:
                if j in excl:
                    continue
                d = float(np.linalg.norm(h - s.xyz[j]))
                ej = s.el(j)
                acc = self._is_acceptor(int(j))
                if polar and acc and d < 2.7:
                    cosang = float(np.dot(_unit(x - h), _unit(s.xyz[j] - h)))
                    if cosang < -0.5:  # X-H...A angle > 120 deg
                        tot -= 1.0 if d >= 1.65 else -5.0 * (1.65 - d)
                        continue
                lim = {"C": 2.6, "S": 2.8}.get(ej, 2.45)
                if d < lim:
                    tot += 10.0 * (lim - d) ** 2
            for z in self.zn_all:
                d = float(np.linalg.norm(h - s.xyz[z]))
                lim = 3.0 if polar else 2.6
                if d < lim:
                    tot += 10.0 * (lim - d) ** 2
            for p in placed:
                if p.parent == parent:
                    continue
                d = float(np.linalg.norm(h - p.pos))
                if d < 2.0:
                    tot += 10.0 * (2.0 - d) ** 2
        return tot

    def place_atom(self, i: int, n: int, placed: list[HAtom]) -> list[HAtom]:
        s = self.s
        x = s.xyz[i]
        e = s.el(i)
        bl = XH[e]
        nb = [j for j in sorted(s.nbrs[i]) if s.el(j) in COV]
        k = len(nb)
        us = [_unit(s.xyz[j] - x) for j in nb]
        out: list[np.ndarray] = []
        rotor = False
        if n == 0:
            return []
        if k == 0 and n == 2:  # water: scan orientations
            rotor = True
            best = None
            half = math.radians(104.5 / 2)
            golden = math.pi * (3 - math.sqrt(5))
            for t in range(400):
                zc = 1 - 2 * (t + 0.5) / 400
                r = math.sqrt(1 - zc * zc)
                b = np.array([r * math.cos(golden * t), r * math.sin(golden * t), zc])
                p0 = _unit(np.cross(b, [1.0, 0.0, 0.0] if abs(b[0]) < 0.9 else [0.0, 1.0, 0.0]))
                p1 = np.cross(b, p0)
                for rot in range(0, 180, 15):
                    ang = math.radians(rot)
                    p = math.cos(ang) * p0 + math.sin(ang) * p1
                    hs = [x + bl * (math.cos(half) * b + sgn * math.sin(half) * p) for sgn in (1, -1)]
                    sc = self.score(hs, i, placed)
                    if best is None or sc < best[0]:
                        best = (sc, hs)
            out = best[1]
        elif self.is_sp2(i) and k == 2 and n == 1:
            out = [x - bl * _unit(us[0] + us[1])]
        elif k == 3 and n == 1:
            out = [x - bl * _unit(us[0] + us[1] + us[2])]
        elif k == 2 and n == 2:
            b = -_unit(us[0] + us[1])
            p = _unit(np.cross(us[0], us[1]))
            h = TETRA / 2
            out = [x + bl * (math.cos(h) * b + sg * math.sin(h) * p) for sg in (1, -1)]
        elif k == 1:
            y = nb[0]
            refs = [j for j in sorted(s.nbrs[y]) if j != i and s.el(j) in COV]
            if not refs:
                raise RuntimeError(f"no torsion reference for {s.atoms[i].resname} {s.atoms[i].atom_name}")
            # Prefer a heavy-atom reference that defines the classical torsion (e.g. CB for SG, CA for CB).
            ref = refs[0]
            if self.is_sp2(i) and n == 2:
                out = [nerf(s.xyz[ref], s.xyz[y], x, bl, math.radians(120), t) for t in (0.0, math.pi)]
            else:
                rotor = True
                ang = {"S": math.radians(96.0), "O": math.radians(108.5)}.get(e, TETRA)
                step = 120 if n == 3 else 360
                best = None
                for deg in range(0, step, 5):
                    hs = [nerf(s.xyz[ref], s.xyz[y], x, bl, ang, math.radians(deg + q * 120)) for q in range(n)]
                    # mild staggering preference relative to ``ref``
                    sc = self.score(hs, i, placed) + 0.3 * (1 + math.cos(3 * math.radians(deg - 180)))
                    if best is None or sc < best[0]:
                        best = (sc, hs)
                out = best[1]
        else:
            raise RuntimeError(f"unhandled H geometry k={k} n={n} for {s.atoms[i].resname} {s.atoms[i].atom_name}")
        return [HAtom(pos=h, parent=i, kind="template", rotor=rotor) for h in out]

    def his_tautomers(self, res_ids: list[int]) -> tuple[dict, dict]:
        """Return {res_idx: protonated N name} and a reason per HIS residue."""
        s = self.s
        choice, why = {}, {}
        for r in res_ids:
            nm = {s.atoms[i].atom_name: i for i in s.residues[r]}
            if s.atoms[s.residues[r][0]].resname != "HIS" or "ND1" not in nm or "NE2" not in nm:
                continue
            nd1, ne2 = nm["ND1"], nm["NE2"]
            if nd1 in self.coord and ne2 not in self.coord:
                choice[r], why[r] = "NE2", "ND1 bound to metal"
            elif ne2 in self.coord and nd1 not in self.coord:
                choice[r], why[r] = "ND1", "NE2 bound to metal"
            else:
                sc = {}
                for name, idx in (("ND1", nd1), ("NE2", ne2)):
                    sc[name] = self.score([self.place_atom(idx, 1, [])[0].pos], idx, [])
                pick = "ND1" if sc["ND1"] < sc["NE2"] - 0.5 else "NE2"
                choice[r] = pick
                why[r] = f"not metal-bound; H-bond/clash score ND1={sc['ND1']:.2f} NE2={sc['NE2']:.2f}"
        return choice, why

    def place(self, keep: set[int], all_res: list[int]) -> tuple[list[HAtom], dict]:
        s = self.s
        his_h, his_why = self.his_tautomers(all_res)
        hs: list[HAtom] = []
        # caps first: one H per covalent bond to a dropped heavy atom
        for i in sorted(keep):
            if s.el(i) not in COV:
                continue
            for j in sorted(s.nbrs[i]):
                if j in keep or s.el(j) not in COV:
                    continue
                pos = s.xyz[i] + XH[s.el(i)] * _unit(s.xyz[j] - s.xyz[i])
                hs.append(HAtom(pos=pos, parent=i, kind="cap", replaces=s.atoms[j].atom_name))
        todo = [(i, self.n_h(i, his_h)) for i in sorted(keep) if s.el(i) in COV]
        # fixed geometry before rotors, water last
        def order(t):
            i, n = t
            k = len([j for j in s.nbrs[i] if s.el(j) in COV])
            return (0 if (k >= 2 or (k == 1 and self.is_sp2(i) and n == 2)) else (2 if k == 0 else 1), i)
        for i, n in sorted(todo, key=order):
            hs.extend(self.place_atom(i, n, hs))
        return hs, {r: (his_h[r], his_why[r]) for r in his_h}


# ---------------------------------------------------------------- checks

def contact_report(s: Structure, keep: set[int], hs: list[HAtom], zn: int) -> list[str]:
    """Overlap check on the written model: every H vs every kept heavy atom and every other H."""
    issues = []
    heavy = sorted(keep)

    def label(i):
        a = s.atoms[i]
        return f"{a.resname}{a.resseq}:{a.atom_name}"

    for a_i, h in enumerate(hs):
        p = h.parent
        excl = {p} | s.nbrs[p]
        hname = f"H({'cap->' + h.replaces if h.kind == 'cap' else 'tmpl'})@{label(p)}"
        polar = s.el(p) in ("N", "O", "S")
        for j in heavy:
            if j in excl:
                continue
            d = float(np.linalg.norm(h.pos - s.xyz[j]))
            if j == zn:
                if d < 2.5:
                    issues.append(f"{hname} .. Zn {d:.2f} A")
                continue
            ej = s.el(j)
            if polar and ej in ("O", "N", "S") and d >= 1.6:
                continue  # H-bond distance, not an overlap
            if d < 2.2:
                issues.append(f"{hname} .. {label(j)} {d:.2f} A")
        for b_i in range(a_i + 1, len(hs)):
            g = hs[b_i]
            if g.parent == p:
                continue
            d = float(np.linalg.norm(h.pos - g.pos))
            if d < 1.8:
                gname = f"H({'cap->' + g.replaces if g.kind == 'cap' else 'tmpl'})@{label(g.parent)}"
                issues.append(f"{hname} .. {gname} {d:.2f} A")
    return issues


def openbabel_comparison(s: Structure, keep: set[int], zn: int, coord: set[int]) -> tuple[int, int]:
    """Run the repo's Open Babel H-addition on the same heavy-atom cut; return (#H, #overlaps)."""
    from scrape_pdb.writer import _append_hydrogens_in_place

    order = [zn] + sorted(i for i in keep if i != zn)
    lines = [str(len(order)), "heavy-atom cut"]
    for i in order:
        a = s.atoms[i]
        c = s.xyz[i] - s.xyz[zn]
        extra = " COORD=1" if i in coord else ""
        lines.append(f"{a.element.strip().title():2s} {c[0]:.6f} {c[1]:.6f} {c[2]:.6f} # RES={a.resname} ATOM={a.atom_name}{extra}")
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "cut.xyz"
        p.write_text("\n".join(lines) + "\n")
        _append_hydrogens_in_place(p)
        out = p.read_text().splitlines()
    n_total = int(out[0])
    hpos = [np.array(list(map(float, ln.split()[1:4]))) for ln in out[2 + len(order):2 + n_total]]
    heavy = np.array([s.xyz[i] - s.xyz[zn] for i in order])
    bad = 0
    for idx, h in enumerate(hpos):
        d = np.linalg.norm(heavy - h, axis=1)
        par = int(np.argmin(d))
        others = [k for k in range(len(order)) if k != par and order[k] not in s.nbrs[order[par]]]
        if any(d[k] < 2.0 for k in others if k != 0) or d[0] < 2.0:
            bad += 1
            continue
        if any(np.linalg.norm(h - g) < 1.5 for g in hpos[idx + 1:]):
            bad += 1
    return len(hpos), bad


def deposited_h_deviation(pdb_path: str, s: Structure, hs: list[HAtom]) -> tuple[list[float], list[float]]:
    """For an entry with deposited H: distance from each template H to the nearest deposited H on the same parent."""
    raw = load_atoms_auto(pdb_path, first_model_only=True)
    dep = defaultdict(list)
    keyed = {(a.chain, a.resseq, a.atom_name): i for i, a in enumerate(s.atoms)}
    for a in raw:
        if _el(a) != "H":
            continue
        best = None
        for j in s.residues[s.res_of[keyed[(a.chain, a.resseq, "CA")]]] if (a.chain, a.resseq, "CA") in keyed else []:
            d = np.linalg.norm(np.array(a.coord) - s.xyz[j])
            if d < 1.4 and (best is None or d < best[0]):
                best = (d, j)
        if best:
            dep[best[1]].append(np.array(a.coord))
    rigid, rot = [], []
    for h in hs:
        if h.kind != "template" or not dep.get(h.parent):
            continue
        d = min(float(np.linalg.norm(h.pos - q)) for q in dep[h.parent])
        (rot if h.rotor else rigid).append(d)
    return rigid, rot


# ---------------------------------------------------------------- output

def write_xyz(path: Path, s: Structure, zn: int, keep: set[int], hs: list[HAtom], comment: str, coord: set[int]) -> None:
    origin = s.xyz[zn]
    order = [zn] + sorted(i for i in keep if i != zn)
    lines = [str(len(order) + len(hs)), comment]

    def meta(a):
        return f"RES={a.resname} CHAIN={a.chain} RESSEQ={(a.resseq + a.icode).strip()}"

    for i in order:
        a = s.atoms[i]
        c = s.xyz[i] - origin
        extra = " COORD=1" if i in coord else ""
        lines.append(f"{a.element.strip().title():2s}  {c[0]: .6f}  {c[1]: .6f}  {c[2]: .6f}  # {meta(a)} ATOM={a.atom_name}{extra}")
    for h in sorted(hs, key=lambda h: (order.index(h.parent), h.kind)):
        a = s.atoms[h.parent]
        c = h.pos - origin
        tag = f"ATOM=HCAP PARENT={a.atom_name} REPLACES={h.replaces}" if h.kind == "cap" else f"ATOM=H PARENT={a.atom_name}"
        lines.append(f"H   {c[0]: .6f}  {c[1]: .6f}  {c[2]: .6f}  # {meta(a)} {tag}")
    path.write_text("\n".join(lines) + "\n")


def model_charge(s: Structure, zn: int, keep: set[int], coord: set[int]) -> int:
    q = 2
    seen = set()
    for i in keep:
        r = s.res_of[i]
        a = s.atoms[i]
        if a.resname == "CYS" and a.atom_name == "SG" and i in coord:
            q -= 1
        if r in seen or i == zn:
            continue
        seen.add(r)
        q += CHARGE.get(a.resname, 0)
    return q


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("pdb", nargs="+", help="PDB files")
    ap.add_argument("--out", required=True)
    ap.add_argument("--radii", nargs="+", type=float, default=[4.0, 6.0])
    ap.add_argument("--coord-max", type=float, default=2.8)
    ap.add_argument("--site", help="only cut this site, e.g. ZnA200")
    ap.add_argument("--variant", action="append", default=[],
                    help="NAME=BASE[+CHAIN:RESSEQ|-CHAIN:RESSEQ|^CHAIN:RESSEQ ...], BASE = coord or a radius in A, "
                         "optionally suffixed 'b' (keep a residue's whole N/CA/C/O backbone if any of its N/C/O "
                         "is inside the radius; backbone-only residues get no side chain). +/- add/remove a "
                         "residue, ^ keeps its full backbone, @ adds it as an N-methylamide cap (N-H + CA only). e.g. medium=6-A:25, large=6+A:24, "
                         "bb=4.8b^A:4^A:7@A:8 (replaces the default coord/radii cuts)")
    args = ap.parse_args()
    variants = []
    for spec in args.variant:
        name, rest = spec.split("=", 1)
        parts = re.split(r"(?=[+\-^@][A-Za-z0-9]+:)", rest)
        base, mods = parts[0], parts[1:]
        bb_rule = base.endswith("b")
        base = base.rstrip("b")
        mode, R = ("coord", None) if base == "coord" else ("radius", float(base))
        variants.append((mode, R, name, [(m[0], *m[1:].split(":", 1)) for m in mods], bb_rule))
    if not variants:
        variants = [("coord", None, "coord", [], False)] + [("radius", r, f"r{r:g}A", [], False) for r in args.radii]

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    manifest = []
    for pdb_path in args.pdb:
        pid = Path(pdb_path).stem
        s = build_structure(pdb_path)
        has_dep_h = any(_el(a) == "H" for a in load_atoms_auto(pdb_path, first_model_only=True))
        zns = zn_indices(s)
        coord_all = set().union(*(coordinating_atoms(s, z, args.coord_max) for z in zns))
        placer = HPlacer(s, zns, coord_all)
        for zn in zns:
            za = s.atoms[zn]
            site = f"Zn{za.chain}{za.resseq}"
            if args.site and site != args.site:
                continue
            coord = coordinating_atoms(s, zn, args.coord_max)
            dz = np.linalg.norm(s.xyz - s.xyz[zn], axis=1)
            for mode, R, tag, mods, bb_rule in variants:
                res_sel = set(select_residues(s, zn, mode, R or 0.0, args.coord_max))
                full_bb, bb_only, n_cap = set(), set(), set()
                if bb_rule and R:
                    for r in res_sel:
                        if s.atoms[s.residues[r][0]].resname not in H_COUNT:
                            continue
                        inside = {s.atoms[i].atom_name for i in s.residues[r] if dz[i] <= R}
                        if inside & {"N", "C", "O"}:
                            full_bb.add(r)
                            if inside <= {"N", "CA", "C", "O"}:
                                bb_only.add(r)
                for op, chain, resseq in mods:
                    hits = [r for r, res in enumerate(s.residues)
                            if (s.atoms[res[0]].chain, s.atoms[res[0]].resseq) == (chain, resseq)]
                    if not hits:
                        raise SystemExit(f"{pid}: no residue {chain}:{resseq}")
                    if op == "@":
                        res_sel.add(hits[0])
                        n_cap.add(hits[0])
                    elif op == "^":
                        res_sel.add(hits[0])
                        full_bb.add(hits[0])
                        bb_only.discard(hits[0])
                    else:
                        (res_sel.add if op == "+" else res_sel.discard)(hits[0])
                res_sel = sorted(res_sel)
                keep, peptides = kept_atoms(s, zn, res_sel, frozenset(full_bb), frozenset(bb_only), frozenset(n_cap))
                hs, his = placer.place(keep, res_sel)
                issues = contact_report(s, keep, hs, zn)
                n_ob, bad_ob = openbabel_comparison(s, keep, zn, coord)
                q = model_charge(s, zn, keep, coord)
                n_el = sum(Z[s.el(i)] for i in keep) + len(hs) - q
                mult = 1 if n_el % 2 == 0 else 2
                res_lbl = [f"{s.atoms[s.residues[r][0]].resname}{s.atoms[s.residues[r][0]].resseq}" for r in res_sel]
                comment = (f"PDB={pid} MODEL=1 SITE={site} CUT={tag} RESIDUES={','.join(res_lbl)} "
                           f"CHARGE={q} MULT={mult} H=template_geometric")
                fname = out / f"{pid}_{site}_{tag}.xyz"
                write_xyz(fname, s, zn, keep, hs, comment, coord)

                # backbone atoms inside the sphere that the CA rule dropped
                dropped_in = []
                if R:
                    for r in res_sel:
                        for i in s.residues[r]:
                            if i not in keep and dz[i] <= R:
                                dropped_in.append(f"{s.atoms[i].resname}{s.atoms[i].resseq}:{s.atoms[i].atom_name}({dz[i]:.2f})")
                # one- or two-residue gaps between selected residues of the same chain
                gaps = []
                for a_, b_ in zip(res_sel, res_sel[1:]):
                    ra, rb = s.atoms[s.residues[a_][0]], s.atoms[s.residues[b_][0]]
                    if ra.chain == rb.chain and ra.resname in H_COUNT and rb.resname in H_COUNT and 2 <= b_ - a_ <= 3:
                        gaps.append(f"{ra.resname}{ra.resseq}..{rb.resname}{rb.resseq}")
                border = []
                if R:
                    for r in range(len(s.residues)):
                        if r == s.res_of[zn]:
                            continue
                        dmin = float(min(dz[i] for i in s.residues[r]))
                        if abs(dmin - R) <= 0.1:
                            a0 = s.atoms[s.residues[r][0]]
                            border.append(f"{a0.resname}{a0.resseq}({dmin:.2f},{'in' if r in res_sel else 'out'})")
                row = {
                    "file": fname.name, "n_heavy": len(keep), "n_H": len(hs),
                    "n_cap": sum(h.kind == "cap" for h in hs), "charge": q, "mult": mult,
                    "residues": " ".join(res_lbl),
                    "peptides": " ".join(f"{res_lbl[res_sel.index(a_)]}-{res_lbl[res_sel.index(b_)]}" for a_, b_ in peptides),
                    "H_overlaps": len(issues), "openbabel_nH": n_ob, "openbabel_overlaps": bad_ob,
                    "his_tautomers": " ".join(f"{s.atoms[s.residues[r][0]].resseq}:H{v[0][1:]}" for r, v in his.items()),
                    "dropped_backbone_in_sphere": " ".join(dropped_in),
                    "gaps": " ".join(gaps), "borderline": " ".join(border),
                }
                if has_dep_h:
                    rigid, rot = deposited_h_deviation(pdb_path, s, hs)
                    row["dep_H_rigid_max"] = f"{max(rigid):.2f}" if rigid else ""
                    row["dep_H_rotor_max"] = f"{max(rot):.2f}" if rot else ""
                manifest.append(row)
                print(f"\n== {fname.name}: {len(keep)} heavy + {len(hs)} H ({row['n_cap']} caps), charge {q}, mult {mult}")
                for k in ("residues", "peptides", "his_tautomers", "dropped_backbone_in_sphere", "gaps", "borderline",
                          "dep_H_rigid_max", "dep_H_rotor_max"):
                    if row.get(k):
                        print(f"   {k}: {row[k]}")
                for r, (nname, why) in his.items():
                    print(f"   HIS{s.atoms[s.residues[r][0]].resseq}: H on {nname} ({why})")
                print(f"   template-H overlaps: {len(issues)}" + "".join(f"\n      {x}" for x in issues))
                print(f"   open babel on same cut: {n_ob} H, {bad_ob} overlapping H")
    keys = sorted({k for r in manifest for k in r}, key=lambda k: list(manifest[0]).index(k) if k in manifest[0] else 99)
    with (out / "manifest.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(manifest)


if __name__ == "__main__":
    main()
