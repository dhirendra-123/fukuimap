"""DFT-level Fukui functions from Q-Chem (5.x and 6.x).

* :func:`write_qchem_inputs` writes the three vertical single points
  (N, N+1, N−1 electrons at one geometry) and a run script.
* :func:`from_qchem_outputs` reads the outputs back (any order) and returns a
  :class:`~fukuimap.results.FukuiResult`.

Charges read: Mulliken (always printed), Hirshfeld (``HIRSHFELD = TRUE``),
CHELPG (``CHELPG = TRUE``), Merz-Kollman (``ESP_CHARGES = 1``) and CM5
(``CM5 = TRUE``). Mulliken spin densities of the radical ions give the Parr
functions. Q-Chem reorients molecules; the geometry check superimposes the
structures first.
"""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np

from . import geometry as G
from .qmoutputs import QMOutput, from_outputs, pick_block, read_text
from .results import FukuiResult

__all__ = ["from_qchem_outputs", "parse_qchem_output", "write_qchem_inputs"]

_NUM = r"-?\d+\.\d+"
_ORIENT_LINE = re.compile(rf"^\s*\d+\s+([A-Z][a-z]?)\s+({_NUM})\s+({_NUM})\s+({_NUM})\s*$")
_TABLES = {
    "mulliken": "Ground-State Mulliken Net Atomic Charges",
    "hirshfeld": "Hirshfeld Atomic Charges",
    "cm5": "Charge Model 5",
    "chelpg": "Ground-State ChElPG Net Atomic Charges",
    "mk": "Merz-Kollman ESP Net Atomic Charges",
}


def _tables(lines: list[str], header: str, n: int) -> list[tuple[np.ndarray, np.ndarray | None]]:
    """Every charge table under `header`: blank line, column titles, dashes, n rows."""
    out = []
    for i, line in enumerate(lines):
        if line.strip() != header:
            continue
        titles = lines[i + 2] if i + 2 < len(lines) else ""
        rows = []
        for row in lines[i + 4: i + 4 + n]:
            tok = row.split()
            try:
                rows.append([float(t) for t in tok[2:4]] if "Spin" in titles else [float(tok[2])])
            except (IndexError, ValueError):
                break
        if len(rows) == n:
            arr = np.array(rows)
            out.append((arr[:, 0], arr[:, 1] if arr.shape[1] > 1 else None))
    return out


def _rem(text: str) -> dict[str, str]:
    """The $rem block of the echoed input, keys lower-case."""
    m = re.search(r"^\s*\$rem\s*\n(.*?)^\s*\$end", text, re.M | re.S | re.I)
    out = {}
    if m:
        for ln in m.group(1).splitlines():
            ln = ln.split("!")[0].strip()
            if ln:
                parts = re.split(r"\s*=\s*|\s+", ln, maxsplit=1)
                if len(parts) == 2:
                    out[parts[0].lower()] = parts[1].strip()
    return out


def parse_qchem_output(source: str | Path) -> QMOutput:
    """Parse a Q-Chem output file (path, .gz path or full text)."""
    path, text = read_text(source)
    if "Q-Chem, Inc." not in text and "Welcome to Q-Chem" not in text:
        raise ValueError(f"{path}: does not look like a Q-Chem output file")
    lines = text.splitlines()

    version = (m.group(1) if (m := re.search(r"Q-Chem (\d+\.\d+(?:\.\d+)?) for", text)) else None)
    mm = re.search(r"^\s*\$molecule\s*\n\s*([+-]?\d+)\s+(\d+)\s*$", text, re.M | re.I)
    if not mm:
        raise ValueError(f"{path}: could not read charge and multiplicity from $molecule "
                         "('read' geometries are not supported; give the geometry explicitly)")
    charge, mult = int(mm.group(1)), int(mm.group(2))
    energies = re.findall(rf"Total energy in the final basis set\s*=\s*({_NUM})", text)

    idx = [i for i, ln in enumerate(lines) if "Standard Nuclear Orientation (Angstroms)" in ln]
    if not idx:
        raise ValueError(f"{path}: no 'Standard Nuclear Orientation' block")
    atoms = []
    for ln in lines[idx[-1] + 3:]:
        m = _ORIENT_LINE.match(ln)
        if not m:
            break
        atoms.append(m)
    elements = [m.group(1) for m in atoms]
    coords = np.array([[float(m.group(k)) for k in (2, 3, 4)] for m in atoms])
    n = len(elements)

    rem = _rem(text)
    method = rem.get("method") or rem.get("exchange", "")
    out = QMOutput(
        path=path, program="qchem", version=version, charge=charge, multiplicity=mult,
        energy=float(energies[-1]) if energies else None, elements=elements, coords=coords,
        keywords=" ".join(f"{k}={v}" for k, v in rem.items()),
        level=f"{method.upper()}/{rem.get('basis', '').upper()}".strip("/"),
        terminated_normally="Thank you very much for using Q-Chem" in text,
    )
    if sm := rem.get("solvent_method"):
        solv = re.search(r"^\s*(?:SolventName|solvent)\s+(\S+)", text, re.M | re.I)
        out.solvation = f"{sm.upper()}" + (f"({solv.group(1)})" if solv else "")
    if s2 := re.findall(r"<S\^2>\s*=\s*(\d+\.\d+)", text):
        s = (mult - 1) / 2
        out.s2, out.s2_ideal = float(s2[-1]), s * (s + 1)

    for scheme, header in _TABLES.items():
        tabs = _tables(lines, header, n)
        if not tabs:
            continue
        best = pick_block([q for q, _ in tabs], charge)
        if best is None:
            continue
        out.charges[scheme] = best
        spin = next((s for q, s in reversed(tabs) if q is best), None)
        if spin is not None:
            out.spins[scheme] = spin
    return out


def from_qchem_outputs(
    *files: str | Path,
    scheme: str = "hirshfeld",
    condense_h: bool = True,
    geometry_tolerance: float = 1e-3,
) -> FukuiResult:
    """Build a FukuiResult from Q-Chem outputs of the N, N+1 and/or N−1 systems
    (any order). See :func:`fukuimap.qmoutputs.from_outputs`."""
    return from_outputs(*files, scheme=scheme, program="qchem", condense_h=condense_h,
                        geometry_tolerance=geometry_tolerance)


# ----------------------------------------------------------------------------- inputs

_RUN_SCRIPT = """#!/usr/bin/env bash
# FukuiMap Q-Chem workflow. qchem must be on PATH (set NT=<threads> to change threads).
set -euo pipefail
cd "$(dirname "$0")"
NT="${{NT:-{nprocs}}}"
for job in neutral anion cation; do
  echo "running $job ..."
  qchem -nt "$NT" "$job.inp" "$job.out"
done
echo "done. Now run:"
echo "  fukuimap qchem neutral.out anion.out cation.out --html fukui_report.html"
"""


def write_qchem_inputs(
    outdir: str | Path,
    *,
    smiles: str | None = None,
    xyz: str | None = None,
    charge: int | None = None,
    multiplicity: int = 1,
    method: str = "b3lyp",
    basis: str = "def2-tzvp",
    dispersion: str | None = "d3_bj",
    solvent: str | None = None,
    solvation_model: str = "SMD",
    nprocs: int = 4,
) -> list[Path]:
    """Write Q-Chem inputs for DFT-level Fukui functions.

    The single points request Hirshfeld and CHELPG charges and switch symmetry
    off; ions are run unrestricted. Give a geometry you trust (``xyz=``, e.g.
    from your own optimisation); with ``smiles`` a GFN2-xTB geometry is used.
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

    ion_mult = multiplicity + 1 if multiplicity == 1 else multiplicity - 1
    written = []
    for name, q, m, unres in (("neutral", charge, multiplicity, multiplicity > 1),
                              ("anion", charge - 1, ion_mult, True), ("cation", charge + 1, ion_mult, True)):
        rem = [f"   method        {method}", f"   basis         {basis}"]
        if dispersion:
            rem.append(f"   dft_d         {dispersion}")
        rem += ["   scf_convergence 8", "   sym_ignore    true", "   hirshfeld     true", "   chelpg        true"]
        if unres:
            rem.append("   unrestricted  true")
        extra = ""
        if solvent:
            if solvation_model.upper() == "SMD":
                rem.append("   solvent_method smd")
                extra = f"\n$smx\n   solvent {solvent}\n$end\n"
            else:
                rem.append("   solvent_method pcm")
                extra = f"\n$solvent\n   SolventName {solvent}\n$end\n"
        text = (f"$comment\n FukuiMap {name} single point\n$end\n\n$molecule\n {q} {m}\n{geom}$end\n\n"
                "$rem\n" + "\n".join(rem) + "\n$end\n" + extra)
        p = outdir / f"{name}.inp"
        p.write_text(text)
        written.append(p)
    run = outdir / "run_fukui.sh"
    run.write_text(_RUN_SCRIPT.format(nprocs=nprocs))
    run.chmod(0o755)
    written.append(run)
    return written
