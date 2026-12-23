"""Program-independent half of the "bring your own DFT" route.

Each parser (ORCA, Gaussian, Q-Chem) turns one output file into a
:class:`QMOutput`. :func:`from_outputs` takes the parent and one or two ion
outputs from any of them, checks that they belong together (same atoms, same
geometry after optimal superposition, same level of theory, normal
termination, spin contamination) and builds a
:class:`~fukuimap.results.FukuiResult`.
"""

from __future__ import annotations

import gzip
import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from . import geometry as G
from .results import FukuiResult, build_result

__all__ = ["PROGRAMS", "SCHEMES", "QMOutput", "detect_program", "from_outputs", "max_deviation",
           "parse_output", "read_text"]

SCHEMES = ("hirshfeld", "cm5", "mulliken", "loewdin", "chelpg", "mk")
PROGRAMS = ("orca", "gaussian", "qchem")

_ELEMENTS = ("H He Li Be B C N O F Ne Na Mg Al Si P S Cl Ar K Ca Sc Ti V Cr Mn Fe Co Ni Cu Zn Ga Ge As "
             "Se Br Kr Rb Sr Y Zr Nb Mo Tc Ru Rh Pd Ag Cd In Sn Sb Te I Xe").split()


def element_symbol(z: int) -> str:
    return _ELEMENTS[z - 1]


@dataclass
class QMOutput:
    """What FukuiMap needs from one single-point output."""

    path: str
    program: str
    version: str | None
    charge: int
    multiplicity: int
    energy: float | None
    elements: list[str]
    coords: np.ndarray                       # Å, shape (n, 3)
    charges: dict[str, np.ndarray] = field(default_factory=dict)
    spins: dict[str, np.ndarray] = field(default_factory=dict)
    keywords: str = ""                       # route / simple input / $rem, for display
    level: str = ""                          # normalised method/basis, compared between files
    solvation: str | None = None
    terminated_normally: bool = False
    s2: float | None = None                  # <S^2> for unrestricted runs
    s2_ideal: float | None = None

    @property
    def n_atoms(self) -> int:
        return len(self.elements)

    @property
    def name(self) -> str:
        return Path(self.path).name


def read_text(source: str | Path) -> tuple[str, str]:
    """Return (path, text) for a path (plain or .gz) or for the text itself."""
    if isinstance(source, Path) or (isinstance(source, str) and "\n" not in source):
        path = str(source)
        if path.endswith(".gz"):
            with gzip.open(path, "rt", errors="replace") as fh:
                return path, fh.read()
        return path, Path(source).read_text(errors="replace")
    return "<text>", source


def detect_program(text: str) -> str:
    head = text[:200000]
    if "O   R   C   A" in head or "Program Version" in head and "ORCA" in head:
        return "orca"
    if "Gaussian, Inc." in head or re.search(r"Gaussian \d\d, Revision", head):
        return "gaussian"
    if "Welcome to Q-Chem" in head or "Q-Chem, Inc." in head:
        return "qchem"
    raise ValueError("could not tell which program wrote this file (ORCA, Gaussian or Q-Chem)")


def parse_output(source: str | Path, program: str = "auto") -> QMOutput:
    """Parse an ORCA, Gaussian or Q-Chem output (path, .gz path, or text)."""
    path, text = read_text(source)
    try:
        prog = detect_program(text) if program == "auto" else program.lower()
        out = _parse(text, prog)
    except ValueError as exc:
        raise ValueError(str(exc).replace("<text>", path) if "<text>" in str(exc) else f"{path}: {exc}") from None
    out.path = path
    return out


def _parse(text: str, prog: str) -> QMOutput:
    if prog == "orca":
        from .orca import parse_orca_output
        out = parse_orca_output(text)
    elif prog == "gaussian":
        from .gaussian import parse_gaussian_output
        out = parse_gaussian_output(text)
    elif prog == "qchem":
        from .qchem import parse_qchem_output
        out = parse_qchem_output(text)
    else:
        raise ValueError(f"program must be one of {PROGRAMS} or 'auto'")
    return out


def max_deviation(a: np.ndarray, b: np.ndarray) -> float:
    """Largest atomic displacement (Å) between two geometries after optimal
    superposition (Kabsch). Gaussian and Q-Chem reorient molecules, so raw
    coordinates of the same geometry can differ by a rotation."""
    a0, b0 = a - a.mean(0), b - b.mean(0)
    u, _, vt = np.linalg.svd(b0.T @ a0)
    d = np.sign(np.linalg.det(u @ vt))
    rot = u @ np.diag([1.0, 1.0, d]) @ vt
    return float(np.linalg.norm(b0 @ rot - a0, axis=1).max())


def pick_block(blocks: list[np.ndarray], total_charge: int, tol: float = 0.05,
               max_abs: float = 3.0) -> np.ndarray | None:
    """Last block of atomic charges that sums to the total charge and has no
    unphysical atomic charge (|q| > max_abs). Guards against mislabelled tables
    printed under the same header, as some Q-Chem versions do."""
    for b in reversed(blocks):
        if abs(float(b.sum()) - total_charge) < tol and float(np.abs(b).max()) <= max_abs:
            return b
    return None


_SCHEME_NAME = {"hirshfeld": "Hirshfeld", "cm5": "CM5", "mulliken": "Mulliken", "loewdin": "Löwdin",
                "chelpg": "CHELPG", "mk": "Merz-Kollman"}

_SCHEME_HELP = {
    "orca": {"hirshfeld": "add  %output print[p_hirshfeld] 1 end", "chelpg": "add '! CHELPG'"},
    "gaussian": {"hirshfeld": "add pop=hirshfeld to the route", "cm5": "add pop=hirshfeld to the route",
                 "chelpg": "add pop=chelpg to the route", "mk": "add pop=mk to the route"},
    "qchem": {"hirshfeld": "set HIRSHFELD = TRUE in $rem", "chelpg": "set CHELPG = TRUE in $rem",
              "mk": "set ESP_CHARGES = 1 in $rem", "cm5": "set CM5 = TRUE in $rem"},
}


def from_outputs(
    *files: str | Path,
    scheme: str = "hirshfeld",
    program: str = "auto",
    condense_h: bool = True,
    geometry_tolerance: float = 1e-3,
) -> FukuiResult:
    """Build a FukuiResult from outputs of the N, N+1 and/or N−1 systems.

    Files may come from ORCA, Gaussian or Q-Chem (all three from the same
    program) and may be given in any order; they are told apart by total
    charge. At least the parent and one ion are needed. Geometries must agree
    within ``geometry_tolerance`` Å after superposition (vertical ionisation and
    attachment), otherwise a ValueError is raised.
    """
    scheme = scheme.lower()
    if scheme not in SCHEMES:
        raise ValueError(f"scheme must be one of {SCHEMES}")
    outs = [parse_output(Path(f), program) for f in files]
    if not 2 <= len(outs) <= 3:
        raise ValueError("Give the parent output plus one or two ion outputs")
    progs = {o.program for o in outs}
    if len(progs) > 1:
        raise ValueError(f"All outputs must come from one program, got {sorted(progs)}")
    prog = outs[0].program

    by_charge = sorted(outs, key=lambda o: o.charge)
    if len(outs) == 3:
        anion, parent, cation = by_charge
        if not (anion.charge + 1 == parent.charge == cation.charge - 1):
            raise ValueError(f"Charges {[o.charge for o in by_charge]} are not q-1, q, q+1")
    else:
        lo, hi = by_charge
        if hi.charge - lo.charge != 1:
            raise ValueError("The two outputs must differ by exactly one charge unit")
        if lo.multiplicity < hi.multiplicity:
            parent, anion, cation = lo, None, hi
        else:
            parent, anion, cation = hi, lo, None

    label = {"orca": "ORCA", "gaussian": "Gaussian", "qchem": "Q-Chem"}[prog]
    warnings: list[str] = []
    for o in (parent, anion, cation):
        if o is None:
            continue
        if not o.terminated_normally:
            warnings.append(f"{o.name}: {label} did not terminate normally")
        if o.s2 is not None and o.s2_ideal is not None and o.s2 - o.s2_ideal > 0.1 * max(o.s2_ideal, 0.75):
            warnings.append(f"{o.name}: spin contamination <S²> = {o.s2:.3f} "
                            f"(ideal {o.s2_ideal:.3f}); treat its Fukui/Parr values with care")
        if o.elements != parent.elements:
            raise ValueError(f"{o.path}: atoms differ from the parent output (same order needed)")
        dev = max_deviation(parent.coords, o.coords)
        if dev > geometry_tolerance:
            raise ValueError(
                f"{o.name}: geometry differs from the parent by {dev:.4f} Å. Fukui functions need "
                "vertical (same-geometry) single points; do not optimise the ions.")
        if scheme not in o.charges:
            hint = _SCHEME_HELP.get(prog, {}).get(scheme, "")
            raise ValueError(f"{o.name}: no {scheme} charges found." + (f" To get them, {hint}." if hint else ""))
        if o.solvation != parent.solvation:
            warnings.append(f"{o.name}: solvation differs from the parent")
        if o.level and parent.level and o.level != parent.level:
            warnings.append(f"{o.name}: level of theory differs from the parent ({o.level} vs {parent.level})")

    xyz = f"{parent.n_atoms}\nfrom {label}\n" + "\n".join(
        f"{e} {x:.6f} {y:.6f} {z:.6f}" for e, (x, y, z) in zip(parent.elements, parent.coords)) + "\n"
    mol = G.mol_from_xyz(xyz, charge=parent.charge)

    def spin(o):
        if o is None or o.multiplicity != 2:
            return None
        return o.spins.get(scheme, o.spins.get("mulliken"))

    shown = (parent.keywords if prog == "orca" else parent.level) or "keywords not echoed"
    method = (f"{label} {parent.version or ''} DFT ({shown}), "
              f"{_SCHEME_NAME[scheme]} charges"
              + (f", {parent.solvation}" if parent.solvation else ""))
    return build_result(
        mol,
        q_n=parent.charges[scheme],
        q_n_plus_1=anion.charges[scheme] if anion else None,
        q_n_minus_1=cation.charges[scheme] if cation else None,
        spin_n_plus_1=spin(anion) if parent.multiplicity == 1 else None,
        spin_n_minus_1=spin(cation) if parent.multiplicity == 1 else None,
        energies={"N": parent.energy, "N+1": anion.energy if anion else None,
                  "N-1": cation.energy if cation else None},
        charge=parent.charge, multiplicity=parent.multiplicity, xyz=xyz, method=" ".join(method.split()),
        condense_h=condense_h, warnings=warnings,
        settings={"engine": prog, "scheme": scheme, "files": [o.path for o in outs],
                  f"{prog}_version": parent.version, "keywords": parent.keywords,
                  "solvent": parent.solvation, "optimize": False},
    )
