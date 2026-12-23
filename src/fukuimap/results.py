"""Engine-independent result object.

xtb (``pipeline.analyze``), ORCA (``orca.from_orca_outputs``) and PySCF
(``dft_pyscf.analyze_dft``) all produce a :class:`FukuiResult`, so the CLI,
the web app and every visualisation work the same for all of them.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

import numpy as np
import pandas as pd
from rdkit import Chem

from . import descriptors as D
from . import geometry as G

Kind = Literal["f_plus", "f_minus", "f_zero", "dual", "parr_plus", "parr_minus"]

KIND_INFO: dict[str, dict[str, str]] = {
    "f_minus": {
        "ascii": "f-", "symbol": "f⁻", "short": "electrophilic attack",
        "title": "Nucleophilic sites (where an electrophile attacks)",
    },
    "f_plus": {
        "ascii": "f+", "symbol": "f⁺", "short": "nucleophilic attack",
        "title": "Electrophilic sites (where a nucleophile attacks)",
    },
    "f_zero": {
        "ascii": "f0", "symbol": "f⁰", "short": "radical attack",
        "title": "Radical attack sites",
    },
    "dual": {
        "ascii": "Dual descriptor", "symbol": "Δf", "short": "dual descriptor",
        "title": "Dual descriptor (red > 0 electrophilic, blue < 0 nucleophilic)",
    },
    "parr_minus": {
        "ascii": "P-", "symbol": "P⁻", "short": "Parr, electrophilic attack",
        "title": "Electrophilic Parr function (spin density of the radical cation)",
    },
    "parr_plus": {
        "ascii": "P+", "symbol": "P⁺", "short": "Parr, nucleophilic attack",
        "title": "Nucleophilic Parr function (spin density of the radical anion)",
    },
}
CORE_KINDS = ("f_minus", "f_plus", "f_zero", "dual")
VALUE_COLS = ["q_N", "f_plus", "f_minus", "f_zero", "dual", "parr_plus", "parr_minus"]


@dataclass
class FukuiResult:
    """Everything computed for one molecule."""

    mol: Chem.Mol                 # RDKit molecule with the geometry used
    smiles: str
    charge: int
    multiplicity: int
    atoms: pd.DataFrame           # per-atom values, all atoms, no condensation
    sites: pd.DataFrame           # per heavy atom (H folded onto parents if requested)
    global_descriptors: dict[str, float]
    energies_hartree: dict[str, float]
    homo_lumo_gap_eV: float | None
    xyz: str
    method: str = ""
    settings: dict = field(default_factory=dict)
    cubes: dict[str, str] = field(default_factory=dict)   # kind -> Gaussian cube text
    warnings: list[str] = field(default_factory=list)

    @property
    def available_kinds(self) -> list[str]:
        return [k for k in KIND_INFO if k in self.sites and self.sites[k].notna().any()]

    def charge_frontier(self, lam: float) -> pd.DataFrame:
        """Experimental charge + frontier scores (see benchmark/charge_frontier/RESULTS.md).

        ``cf_minus = f⁻ − lam·q`` (electrophilic attack) and ``cf_plus = f⁺ + lam·q``
        (nucleophilic attack), with q the condensed charge of the neutral molecule.
        ``lam = 0`` gives the plain Fukui indices. No value of ``lam`` is validated
        as better than plain Fukui on the benchmarks, so there is no default.
        """
        out = self.sites[["atom", "index", "q_N"]].copy()
        if "f_minus" in self.sites:
            out["cf_minus"] = self.sites["f_minus"] - lam * self.sites["q_N"]
        if "f_plus" in self.sites:
            out["cf_plus"] = self.sites["f_plus"] + lam * self.sites["q_N"]
        return out

    def top(self, kind: Kind = "f_minus", n: int = 3, elements: list[str] | None = None,
            ascending: bool = False) -> pd.DataFrame:
        """The ``n`` highest-ranked sites for a descriptor (NaN rows dropped).

        For ``kind='dual'`` use ``ascending=True`` to get the most nucleophilic sites.
        """
        df = self.sites.dropna(subset=[kind])
        if elements:
            df = df[df["element"].isin(elements)]
        return df.sort_values(kind, ascending=ascending).head(n)

    def summary(self, n: int = 3) -> str:
        g = self.global_descriptors
        lines = [
            f"SMILES: {self.smiles}   charge {self.charge}   multiplicity {self.multiplicity}",
            f"Method: {self.method}",
        ]
        parts = []
        for key, label in (("IP_eV", "IP"), ("EA_eV", "EA"), ("hardness_eV", "hardness"),
                           ("electrophilicity_eV", "electrophilicity ω")):
            if key in g:
                parts.append(f"{label} {g[key]:.2f} eV")
        if parts:
            lines.append(" | ".join(parts))
        for kind in ("f_plus", "f_minus", "f_zero", "parr_plus", "parr_minus"):
            if kind not in self.available_kinds:
                continue
            top = self.top(kind, n)
            sites = ", ".join(f"{r.atom} ({getattr(r, kind):.3f})" for r in top.itertuples())
            lines.append(f"{KIND_INFO[kind]['symbol']:>3} {KIND_INFO[kind]['short']:<26}: {sites}")
        lines += [f"warning: {w}" for w in self.warnings]
        return "\n".join(lines)

    def to_dict(self) -> dict:
        return {
            "smiles": self.smiles, "charge": self.charge, "multiplicity": self.multiplicity,
            "method": self.method, "settings": self.settings, "global": self.global_descriptors,
            "energies_hartree": self.energies_hartree, "homo_lumo_gap_eV": self.homo_lumo_gap_eV,
            "warnings": self.warnings,
            "sites": _records(self.sites), "atoms": _records(self.atoms),
        }


def _records(df: pd.DataFrame) -> list[dict]:
    return [{k: (None if isinstance(v, float) and np.isnan(v) else v) for k, v in row.items()}
            for row in df.to_dict(orient="records")]


def _nan(n: int) -> np.ndarray:
    return np.full(n, np.nan)


def build_result(
    mol: Chem.Mol,
    *,
    q_n: np.ndarray,
    q_n_plus_1: np.ndarray | None,
    q_n_minus_1: np.ndarray | None,
    energies: dict[str, float | None],
    charge: int,
    multiplicity: int,
    xyz: str,
    method: str,
    settings: dict,
    smiles: str | None = None,
    spin_n_plus_1: np.ndarray | None = None,
    spin_n_minus_1: np.ndarray | None = None,
    condense_h: bool = True,
    ip_ea_shift_eV: float = 0.0,
    homo_lumo_gap_eV: float | None = None,
    cubes: dict[str, str] | None = None,
    warnings: list[str] | None = None,
) -> FukuiResult:
    """Assemble a :class:`FukuiResult` from per-atom charges (and optional spins).

    Either ion may be missing: the descriptors that need it become NaN.
    """
    warnings = list(warnings or [])
    n_atoms = mol.GetNumAtoms()
    q0 = np.asarray(q_n, float)
    qa = np.asarray(q_n_plus_1, float) if q_n_plus_1 is not None else None
    qc = np.asarray(q_n_minus_1, float) if q_n_minus_1 is not None else None
    for arr in (q0, qa, qc):
        if arr is not None and arr.shape != (n_atoms,):
            raise ValueError(f"charge array has {arr.shape[0]} entries, molecule has {n_atoms} atoms")

    f_plus = q0 - qa if qa is not None else _nan(n_atoms)
    f_minus = qc - q0 if qc is not None else _nan(n_atoms)
    both = qa is not None and qc is not None
    f_zero = 0.5 * (f_plus + f_minus) if both else _nan(n_atoms)
    dual = f_plus - f_minus if both else _nan(n_atoms)

    labels = G.atom_labels(mol)
    elements = [a.GetSymbol() for a in mol.GetAtoms()]
    atoms = pd.DataFrame({
        "atom": labels, "index": np.arange(n_atoms), "element": elements, "q_N": q0,
        "f_plus": f_plus, "f_minus": f_minus, "f_zero": f_zero, "dual": dual,
        "parr_plus": np.asarray(spin_n_plus_1, float) if spin_n_plus_1 is not None else _nan(n_atoms),
        "parr_minus": np.asarray(spin_n_minus_1, float) if spin_n_minus_1 is not None else _nan(n_atoms),
    })

    # Global descriptors from whichever energies are available.
    e0, ea_, ec = energies.get("N"), energies.get("N+1"), energies.get("N-1")
    glob: dict[str, float] = {}
    if e0 is not None and ea_ is not None and ec is not None:
        try:
            glob = D.global_descriptors(e0, ea_, ec, ip_ea_shift_eV=ip_ea_shift_eV)
        except ValueError as exc:
            warnings.append(str(exc))
    else:
        if e0 is not None and ec is not None:
            glob["IP_eV"] = (ec - e0) * D.HARTREE_TO_EV - ip_ea_shift_eV
        if e0 is not None and ea_ is not None:
            glob["EA_eV"] = (e0 - ea_) * D.HARTREE_TO_EV - ip_ea_shift_eV

    parents = G.hydrogen_parents(mol)
    heavy = [i for i, a in enumerate(mol.GetAtoms()) if a.GetAtomicNum() > 1] or list(range(n_atoms))
    if condense_h:
        sites = pd.DataFrame({
            c: (D.condense_hydrogens(np.nan_to_num(atoms[c].to_numpy()), parents)[heavy]
                if atoms[c].notna().any() else _nan(len(heavy)))
            for c in VALUE_COLS
        })
    else:
        sites = atoms.loc[heavy, VALUE_COLS].reset_index(drop=True)
    sites.insert(0, "n_H", [mol.GetAtomWithIdx(i).GetTotalNumHs(includeNeighbors=True) for i in heavy])
    sites.insert(0, "element", [elements[i] for i in heavy])
    sites.insert(0, "index", heavy)
    sites.insert(0, "atom", [labels[i] for i in heavy])
    if "electrophilicity_eV" in glob:
        sites["local_electrophilicity_eV"] = glob["electrophilicity_eV"] * sites["f_plus"]

    if smiles is None:
        try:
            smiles = Chem.MolToSmiles(Chem.RemoveHs(mol))
        except Exception:
            smiles = "(from geometry)"

    return FukuiResult(
        mol=mol, smiles=smiles, charge=charge, multiplicity=multiplicity, atoms=atoms, sites=sites,
        global_descriptors=glob, energies_hartree={k: v for k, v in energies.items() if v is not None},
        homo_lumo_gap_eV=homo_lumo_gap_eV, xyz=xyz, method=method,
        settings={**settings, "condense_h": condense_h}, cubes=cubes or {}, warnings=warnings,
    )
