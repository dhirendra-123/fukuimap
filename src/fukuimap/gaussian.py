"""DFT-level Fukui functions from Gaussian (09 and 16).

* :func:`write_gaussian_inputs` writes the three vertical single points
  (N, N+1, N−1 electrons at one geometry) as .gjf files, optionally preceded by
  a neutral optimisation, plus a run script.
* :func:`from_gaussian_outputs` reads the three .log files back (any order)
  and returns a :class:`~fukuimap.results.FukuiResult`.

Charges read: Mulliken (always printed), Hirshfeld and CM5 (``pop=hirshfeld``),
CHELPG (``pop=chelpg``) and Merz-Kollman (``pop=mk``). Spin densities of the
radical ions (Mulliken, and Hirshfeld when printed) give the Parr functions.
Gaussian reorients molecules unless ``nosymm`` is used; the geometry check
superimposes the structures first, so either way works.
"""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np

from . import geometry as G
from .qmoutputs import QMOutput, element_symbol, from_outputs, pick_block, read_text
from .results import FukuiResult

__all__ = ["from_gaussian_outputs", "parse_gaussian_output", "write_gaussian_inputs"]

_NUM = r"-?\d+\.\d+"
_ORIENT_LINE = re.compile(rf"^\s*\d+\s+(\d+)\s+-?\d+\s+({_NUM})\s+({_NUM})\s+({_NUM})\s*$")
_ATOM_LINE = re.compile(rf"^\s*\d+\s+[A-Z][a-z]?\s+({_NUM})(?:\s+({_NUM}))?")


def _blocks(lines: list[str], header: re.Pattern, n: int, skip: int, cols: tuple[int, ...]) -> list[list[list[float]]]:
    """Every n-line table that follows a header line (after `skip` lines)."""
    out = []
    for i, line in enumerate(lines):
        if header.search(line):
            rows = []
            for row in lines[i + 1 + skip: i + 1 + skip + n]:
                tok = row.split()
                try:
                    rows.append([float(tok[c]) for c in cols])
                except (IndexError, ValueError):
                    break
            if len(rows) == n:
                out.append(rows)
    return out


def _route(text: str) -> str:
    """The route section (lines starting with # between dashed lines)."""
    m = re.search(r"^ -+\n( #.*?)\n -+\n", text, re.M | re.S)
    return " ".join(m.group(1).split()) if m else ""


def parse_gaussian_output(source: str | Path) -> QMOutput:
    """Parse a Gaussian 09/16 log file (path, .gz path or full text)."""
    path, text = read_text(source)
    if "Gaussian, Inc." not in text and not re.search(r"Gaussian \d\d, Revision", text):
        raise ValueError(f"{path}: does not look like a Gaussian output file")
    lines = text.splitlines()

    version = (f"{m.group(1)} Rev. {m.group(2)}"
               if (m := re.search(r"Gaussian (\d\d), Revision (\S+?),?\s", text)) else None)
    cm = re.search(r"Charge\s*=\s*(-?\d+)\s+Multiplicity\s*=\s*(\d+)", text)
    if not cm:
        raise ValueError(f"{path}: could not find 'Charge = ... Multiplicity = ...'")
    energies = re.findall(r"SCF Done:\s+E\(\S+\)\s*=\s*(-?\d+\.\d+)", text)

    # Geometry: last "Input orientation" (atom order as in the input), else last "Standard orientation".
    idx = [i for i, ln in enumerate(lines) if "Input orientation:" in ln]
    if not idx:
        idx = [i for i, ln in enumerate(lines) if "Standard orientation:" in ln]
    if not idx:
        raise ValueError(f"{path}: no 'Input orientation' or 'Standard orientation' block")
    atoms = []
    for ln in lines[idx[-1] + 5:]:
        m = _ORIENT_LINE.match(ln)
        if not m:
            break
        atoms.append(m)
    elements = [element_symbol(int(m.group(1))) for m in atoms]
    coords = np.array([[float(m.group(k)) for k in (2, 3, 4)] for m in atoms])
    n = len(elements)
    charge, mult = int(cm.group(1)), int(cm.group(2))

    route = _route(text)
    func = (m.group(1) if (m := re.search(r"SCF Done:\s+E\((\S+)\)", text)) else "")
    func = re.sub(r"^(R|U|RO)(?=[A-Z])", "", func)          # RB3LYP / UB3LYP -> B3LYP
    basis = (m.group(1) if (m := re.search(r"Standard basis:\s+(\S+)", text)) else "")
    out = QMOutput(
        path=path, program="gaussian", version=version, charge=charge, multiplicity=mult,
        energy=float(energies[-1]) if energies else None, elements=elements, coords=coords,
        keywords=route, level=f"{func}/{basis}".strip("/"),
        terminated_normally=bool(re.search(r"Normal termination of Gaussian", text)) and
        "Error termination" not in text,
    )
    if re.search(r"\bscrf\b", route, re.I):
        out.solvation = (m.group(1).rstrip(",") if (m := re.search(r"Solvent\s*:\s*(\S+)", text)) else "SCRF")
    if s2 := re.findall(r"S\*\*2 before annihilation\s+(\d+\.\d+)", text):
        s = (mult - 1) / 2
        out.s2, out.s2_ideal = float(s2[-1]), s * (s + 1)

    # Mulliken ("Mulliken charges:" or "Mulliken charges and spin densities:"); not the H-summed table.
    mull = _blocks(lines, re.compile(r"^ Mulliken charges( and spin densities)?:\s*$"), n, 1, (2, 3)) or \
        _blocks(lines, re.compile(r"^ Mulliken (atomic )?charges:\s*$"), n, 1, (2,))
    if mull:
        arr = np.array(mull[-1])
        out.charges["mulliken"] = arr[:, 0]
        if arr.shape[1] > 1:
            out.spins["mulliken"] = arr[:, 1]

    hir = _blocks(lines, re.compile(r"Hirshfeld charges, spin densities, dipoles, and CM5 charges"), n, 1,
                  (2, 3, 7))
    if hir:
        arr = np.array(hir[-1])
        out.charges["hirshfeld"], out.charges["cm5"] = arr[:, 0], arr[:, 2]
        if mult > 1:
            out.spins["hirshfeld"] = arr[:, 1]

    # ESP-fitted charges: "Breneman" radii = CHELPG, "Merz-Kollman" = MK.
    esp = [np.array(b)[:, 0] for b in _blocks(lines, re.compile(r"^ ESP charges:"), n, 1, (2,))]
    if esp and (best := pick_block(esp, charge)) is not None:
        model = "chelpg" if re.search(r"Breneman|ChelpG", text, re.I) else "mk"
        out.charges[model] = best
    return out


def from_gaussian_outputs(
    *files: str | Path,
    scheme: str = "hirshfeld",
    condense_h: bool = True,
    geometry_tolerance: float = 1e-3,
) -> FukuiResult:
    """Build a FukuiResult from Gaussian logs of the N, N+1 and/or N−1 systems
    (any order). See :func:`fukuimap.qmoutputs.from_outputs`."""
    return from_outputs(*files, scheme=scheme, program="gaussian", condense_h=condense_h,
                        geometry_tolerance=geometry_tolerance)


# ----------------------------------------------------------------------------- inputs

_RUN_SCRIPT = """#!/usr/bin/env bash
# FukuiMap Gaussian workflow. g16 (or g09: set G16=g09) must be on PATH.
set -euo pipefail
cd "$(dirname "$0")"
G16="${{G16:-g16}}"
{opt_line}for job in neutral anion cation; do
  echo "running $job ..."
  "$G16" < "$job.gjf" > "$job.log"
done
echo "done. Now run:"
echo "  fukuimap gaussian neutral.log anion.log cation.log --html fukui_report.html"
"""


def _gjf(name: str, route: str, title: str, charge: int, mult: int, geometry: str | None,
         nprocs: int, mem: str, oldchk: str | None) -> str:
    head = [f"%nprocshared={nprocs}", f"%mem={mem}"]
    if oldchk:
        head.append(f"%oldchk={oldchk}")
    head.append(f"%chk={name}.chk")
    body = [f"#p {route}", "", title, "", f"{charge} {mult}"]
    if geometry:
        body.append(geometry.rstrip("\n"))
    return "\n".join(head + body) + "\n\n"


def write_gaussian_inputs(
    outdir: str | Path,
    *,
    smiles: str | None = None,
    xyz: str | None = None,
    charge: int | None = None,
    multiplicity: int = 1,
    method: str = "B3LYP/def2TZVP EmpiricalDispersion=GD3BJ",
    opt_method: str = "B3LYP/def2SVP EmpiricalDispersion=GD3BJ",
    optimize: bool = False,
    solvent: str | None = None,
    solvation_model: str = "SMD",
    nprocs: int = 4,
    mem: str = "8GB",
) -> list[Path]:
    """Write Gaussian inputs for DFT-level Fukui functions.

    ``method`` is the functional/basis part of the route. The single points ask
    for ``pop=hirshfeld`` (Hirshfeld and CM5; Mulliken is always printed) and
    ``nosymm``; ions are run unrestricted. With ``optimize=True`` an
    ``opt.gjf`` is written and the single points read its geometry from
    ``opt.chk`` (``geom=check``). With ``smiles`` a GFN2-xTB geometry is made first.
    """
    if (smiles is None) == (xyz is None):
        raise ValueError("Give exactly one of smiles= or xyz=")
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    if smiles is not None:
        from .pipeline import analyze
        pre = analyze(smiles, condense_h=False)
        xyz, charge = pre.xyz, pre.charge if charge is None else charge
    charge = 0 if charge is None else charge
    mol = G.mol_from_xyz(xyz, charge=charge)
    conf = mol.GetConformer()
    geom = "".join(
        f" {a.GetSymbol():<2} {conf.GetAtomPosition(i).x:14.8f} {conf.GetAtomPosition(i).y:14.8f}"
        f" {conf.GetAtomPosition(i).z:14.8f}\n" for i, a in enumerate(mol.GetAtoms()))
    (outdir / "start.xyz").write_text(G.mol_to_xyz(mol, "FukuiMap start geometry"))

    scrf = f" scrf=({solvation_model.lower()},solvent={solvent})" if solvent else ""
    ion_mult = multiplicity + 1 if multiplicity == 1 else multiplicity - 1
    written = []
    if optimize:
        p = outdir / "opt.gjf"
        p.write_text(_gjf("opt", f"{opt_method} opt freq{scrf}", "FukuiMap neutral optimisation",
                          charge, multiplicity, geom, nprocs, mem, None))
        written.append(p)
    sp = "pop=hirshfeld nosymm scf=tight"
    jobs = {"neutral": ("", charge, multiplicity), "anion": ("U", charge - 1, ion_mult),
            "cation": ("U", charge + 1, ion_mult)}
    for name, (prefix, q, m) in jobs.items():
        meth = method if not prefix or method.upper().startswith("U") else prefix + method
        route = f"{meth} {sp}{scrf}" + (" geom=check" if optimize else "")
        p = outdir / f"{name}.gjf"
        p.write_text(_gjf(name, route, f"FukuiMap {name} single point", q, m,
                          None if optimize else geom, nprocs, mem, "opt.chk" if optimize else None))
        written.append(p)
    opt_line = ('echo "optimising neutral ..."\n"$G16" < opt.gjf > opt.log\n' if optimize else "")
    run = outdir / "run_fukui.sh"
    run.write_text(_RUN_SCRIPT.format(opt_line=opt_line))
    run.chmod(0o755)
    written.append(run)
    return written
