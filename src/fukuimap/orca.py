"""DFT-level Fukui functions from ORCA.

Two halves:

* :func:`write_orca_inputs` writes the three vertical single points (N, N+1,
  N−1 electrons at one geometry), optionally preceded by a neutral geometry
  optimisation, plus a run script. Copy the folder to your cluster and run it.
* :func:`from_orca_outputs` reads the three ``.out`` files back and returns a
  :class:`~fukuimap.results.FukuiResult` (same object as the xtb route), with
  condensed Fukui indices from Hirshfeld, Mulliken, Löwdin or CHELPG charges
  and Parr functions from the ions' spin populations.

Parsing is plain-text and was tested on ORCA 5.0, 6.0 and 6.1 outputs.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from . import geometry as G
from .results import FukuiResult, build_result

__all__ = ["OrcaOutput", "SCHEMES", "from_orca_outputs", "parse_orca_output", "write_orca_inputs"]

SCHEMES = ("hirshfeld", "mulliken", "loewdin", "chelpg")

_NUM = r"-?\d+\.\d+"
_POP_LINE = re.compile(rf"^\s*(\d+)\s+([A-Za-z]{{1,2}})\s*:\s*({_NUM})(?:\s+({_NUM}))?\s*$")
_HIRSH_LINE = re.compile(rf"^\s*(\d+)\s+([A-Za-z]{{1,2}})\s+({_NUM})\s+({_NUM})\s*$")
_COORD_LINE = re.compile(rf"^\s*([A-Za-z]{{1,2}})\s+({_NUM})\s+({_NUM})\s+({_NUM})\s*$")


@dataclass
class OrcaOutput:
    path: str
    version: str | None
    charge: int
    multiplicity: int
    energy: float | None
    elements: list[str]
    coords: np.ndarray                       # Å, shape (n, 3)
    charges: dict[str, np.ndarray] = field(default_factory=dict)
    spins: dict[str, np.ndarray] = field(default_factory=dict)
    keywords: str = ""
    solvation: str | None = None
    terminated_normally: bool = False
    s2: float | None = None            # <S^2> for unrestricted runs
    s2_ideal: float | None = None

    @property
    def n_atoms(self) -> int:
        return len(self.elements)


def _last_index(lines: list[str], pattern: re.Pattern) -> int | None:
    idx = None
    for i, line in enumerate(lines):
        if pattern.search(line):
            idx = i
    return idx


def _read_block(lines: list[str], start: int, regex: re.Pattern, n_max: int) -> list[re.Match]:
    out = []
    for line in lines[start:]:
        m = regex.match(line)
        if m:
            out.append(m)
            if len(out) == n_max:
                break
        elif out:  # block ended
            break
    return out


def parse_orca_output(source: str | Path) -> OrcaOutput:
    """Parse an ORCA output file (path or full text)."""
    path = "<text>"
    if isinstance(source, Path) or (isinstance(source, str) and "\n" not in source):
        path = str(source)
        if path.endswith(".gz"):
            import gzip
            with gzip.open(path, "rt", errors="replace") as fh:
                text = fh.read()
        else:
            text = Path(source).read_text(errors="replace")
    else:
        text = source
    lines = text.splitlines()

    if "O   R   C   A" not in text and "Program Version" not in text:
        raise ValueError(f"{path}: does not look like an ORCA output file")

    version = (m.group(1) if (m := re.search(r"Program Version\s+(\S+)", text)) else None)
    charges_found = re.findall(r"Total Charge\s+Charge\s+\.+\s+(-?\d+)", text)
    mults_found = re.findall(r"Multiplicity\s+Mult\s+\.+\s+(\d+)", text)
    if not charges_found or not mults_found:
        raise ValueError(f"{path}: could not find total charge / multiplicity")
    energies = re.findall(rf"FINAL SINGLE POINT ENERGY\s+({_NUM})", text)

    # Geometry: last Cartesian block (final geometry for optimisations).
    ci = _last_index(lines, re.compile(r"CARTESIAN COORDINATES \(ANGSTROEM\)"))
    if ci is None:
        raise ValueError(f"{path}: no 'CARTESIAN COORDINATES (ANGSTROEM)' block")
    coord_matches = _read_block(lines, ci + 2, _COORD_LINE, 100000)
    elements = [m.group(1).capitalize() for m in coord_matches]
    coords = np.array([[float(m.group(k)) for k in (2, 3, 4)] for m in coord_matches])
    n = len(elements)

    out = OrcaOutput(
        path=path, version=version, charge=int(charges_found[-1]), multiplicity=int(mults_found[-1]),
        energy=float(energies[-1]) if energies else None, elements=elements, coords=coords,
        terminated_normally="ORCA TERMINATED NORMALLY" in text,
    )

    s2 = re.findall(rf"Expectation value of <S\*\*2>\s*:\s*({_NUM})", text)
    s2i = re.findall(rf"Ideal value S\*\(S\+1\) for S=\S+\s*:\s*({_NUM})", text)
    if s2:
        out.s2, out.s2_ideal = float(s2[-1]), float(s2i[-1]) if s2i else None

    # Simple-input keywords echoed in the INPUT FILE section ("|  1> ! B3LYP ...")
    out.keywords = " ".join(m.strip() for m in re.findall(r"^\|\s*\d+>\s*!(.*)$", text, re.M)).strip()
    if "CPCM SOLVATION MODEL" in text or re.search(r"\bC-?PCM\b", out.keywords, re.I):
        out.solvation = "SMD" if re.search(r"\bSMD\b", text) else "CPCM"

    for scheme, header in (("mulliken", r"^MULLIKEN ATOMIC CHARGES"),
                           ("loewdin", r"^LOEWDIN ATOMIC CHARGES")):
        hi = _last_index(lines, re.compile(header))
        if hi is not None:
            ms = _read_block(lines, hi + 1, _POP_LINE, n)
            if len(ms) == n:
                out.charges[scheme] = np.array([float(m.group(3)) for m in ms])
                if ms[0].group(4) is not None:
                    out.spins[scheme] = np.array([float(m.group(4)) for m in ms])

    hi = _last_index(lines, re.compile(r"^HIRSHFELD ANALYSIS"))
    if hi is not None:
        ms = _read_block(lines, hi + 1, _HIRSH_LINE, n)
        if len(ms) == n:
            out.charges["hirshfeld"] = np.array([float(m.group(3)) for m in ms])
            out.spins["hirshfeld"] = np.array([float(m.group(4)) for m in ms])

    hi = _last_index(lines, re.compile(r"^CHELPG Charges"))
    if hi is not None:
        ms = _read_block(lines, hi + 1, _POP_LINE, n)
        if len(ms) == n:
            out.charges["chelpg"] = np.array([float(m.group(3)) for m in ms])
    return out


def from_orca_outputs(
    *files: str | Path,
    scheme: str = "hirshfeld",
    condense_h: bool = True,
    geometry_tolerance: float = 1e-3,
) -> FukuiResult:
    """Build a FukuiResult from ORCA outputs of the N, N+1 and/or N−1 systems.

    Files may be given in any order; they are told apart by total charge
    (the neutral/parent is the one whose charge lies between the others, or the
    closed-shell one when only two are given). At least the parent and one ion
    are needed. All geometries must agree within ``geometry_tolerance`` Å
    (vertical ionisation/attachment), otherwise a ValueError is raised.
    """
    scheme = scheme.lower()
    if scheme not in SCHEMES:
        raise ValueError(f"scheme must be one of {SCHEMES}")
    outs = [parse_orca_output(Path(f)) for f in files]
    if not 2 <= len(outs) <= 3:
        raise ValueError("Give the parent output plus one or two ion outputs")

    by_charge = sorted(outs, key=lambda o: o.charge)
    if len(outs) == 3:
        anion, parent, cation = by_charge
        if not (anion.charge + 1 == parent.charge == cation.charge - 1):
            raise ValueError(f"Charges {[o.charge for o in by_charge]} are not q-1, q, q+1")
    else:
        lo, hi = by_charge
        if hi.charge - lo.charge != 1:
            raise ValueError("The two outputs must differ by exactly one charge unit")
        # parent = the one with the lower multiplicity (closed shell, usually)
        if lo.multiplicity < hi.multiplicity:
            parent, anion, cation = lo, None, hi
        else:
            parent, anion, cation = hi, lo, None

    warnings: list[str] = []
    for o in (parent, anion, cation):
        if o is None:
            continue
        if not o.terminated_normally:
            warnings.append(f"{Path(o.path).name}: ORCA did not terminate normally")
        if o.s2 is not None and o.s2_ideal is not None and o.s2 - o.s2_ideal > 0.1 * max(o.s2_ideal, 0.75):
            warnings.append(f"{Path(o.path).name}: spin contamination <S²> = {o.s2:.3f} "
                            f"(ideal {o.s2_ideal:.3f}); treat its Fukui/Parr values with care")
        if o.elements != parent.elements:
            raise ValueError(f"{o.path}: atoms differ from the parent output")
        dev = float(np.abs(o.coords - parent.coords).max())
        if dev > geometry_tolerance:
            raise ValueError(
                f"{Path(o.path).name}: geometry differs from the parent by {dev:.4f} Å. Fukui "
                "functions need vertical (same-geometry) single points; do not optimise the ions."
            )
        if scheme not in o.charges:
            raise ValueError(
                f"{Path(o.path).name}: no {scheme} charges found. For Hirshfeld add\n"
                "  %output print[p_hirshfeld] 1 end\nfor CHELPG add '! CHELPG'."
            )
        if o.solvation != parent.solvation:
            warnings.append(f"{Path(o.path).name}: solvation model differs from the parent")
        kw = re.sub(r"\b(UKS|RKS|ROKS|UHF|RHF)\b", "", o.keywords, flags=re.I).split()
        kw0 = re.sub(r"\b(UKS|RKS|ROKS|UHF|RHF)\b", "", parent.keywords, flags=re.I).split()
        if sorted(k.lower() for k in kw) != sorted(k.lower() for k in kw0):
            warnings.append(f"{Path(o.path).name}: keywords differ from the parent ('{o.keywords}')")

    xyz = f"{parent.n_atoms}\nfrom ORCA\n" + "\n".join(
        f"{e} {x:.6f} {y:.6f} {z:.6f}" for e, (x, y, z) in zip(parent.elements, parent.coords)) + "\n"
    mol = G.mol_from_xyz(xyz, charge=parent.charge)

    def spin(o):
        if o is None or o.multiplicity != 2:
            return None
        return o.spins.get(scheme, o.spins.get("mulliken"))

    method = (f"ORCA {parent.version or ''} DFT ({parent.keywords or 'keywords not echoed'}), "
              f"{scheme.capitalize()} charges" + (f", {parent.solvation}" if parent.solvation else ""))
    return build_result(
        mol,
        q_n=parent.charges[scheme],
        q_n_plus_1=anion.charges[scheme] if anion else None,
        q_n_minus_1=cation.charges[scheme] if cation else None,
        spin_n_plus_1=spin(anion) if parent.multiplicity == 1 else None,
        spin_n_minus_1=spin(cation) if parent.multiplicity == 1 else None,
        energies={"N": parent.energy, "N+1": anion.energy if anion else None,
                  "N-1": cation.energy if cation else None},
        charge=parent.charge, multiplicity=parent.multiplicity, xyz=xyz, method=method.replace("  ", " "),
        condense_h=condense_h, warnings=warnings,
        settings={"engine": "orca", "scheme": scheme, "files": [o.path for o in outs],
                  "orca_version": parent.version, "keywords": parent.keywords,
                  "solvent": parent.solvation, "optimize": False},
    )


# ----------------------------------------------------------------------------- inputs

_RUN_SCRIPT = """#!/usr/bin/env bash
# FukuiMap ORCA workflow. ORCA must be on PATH, or set ORCA=/full/path/to/orca
# (use the full path when running ORCA in parallel).
set -euo pipefail
cd "$(dirname "$0")"
ORCA="${{ORCA:-$(command -v orca)}}"
{opt_line}for job in neutral anion cation; do
  echo "running $job ..."
  "$ORCA" "$job.inp" > "$job.out"
done
echo "done. Now run:"
echo "  fukuimap orca neutral.out anion.out cation.out --html fukui_report.html"
"""


def _orca_block(keywords: str, charge: int, mult: int, geometry: str, nprocs: int, maxcore: int,
                solvent: str | None, model: str, scheme_extra: str, from_file: str | None) -> str:
    lines = [f"! {keywords}", f"%pal nprocs {nprocs} end", f"%maxcore {maxcore}"]
    if solvent:
        if model.upper() == "SMD":
            lines.append(f'%cpcm smd true\n  SMDsolvent "{solvent}"\nend')
            lines[0] += " CPCM"
        else:
            lines[0] += f" CPCM({solvent})"
    lines.append("%output\n  print[p_hirshfeld] 1\nend")
    if scheme_extra:
        lines[0] += f" {scheme_extra}"
    if from_file:
        lines.append(f"* xyzfile {charge} {mult} {from_file}")
    else:
        lines.append(f"* xyz {charge} {mult}\n{geometry}*")
    return "\n".join(lines) + "\n"


def write_orca_inputs(
    outdir: str | Path,
    *,
    smiles: str | None = None,
    xyz: str | None = None,
    charge: int | None = None,
    multiplicity: int = 1,
    method: str = "B3LYP D3BJ def2-TZVP",
    opt_method: str | None = "B3LYP D3BJ def2-SVP",
    optimize: bool = False,
    solvent: str | None = None,
    solvation_model: str = "CPCM",
    nprocs: int = 4,
    maxcore: int = 2000,
    chelpg: bool = True,
) -> list[Path]:
    """Write ORCA inputs for DFT-level Fukui functions.

    With ``smiles`` a GFN2-xTB geometry is generated first (needs xtb). With
    ``optimize=True`` an ``opt.inp`` (neutral optimisation + frequencies) is
    written and the three single points read its final geometry ``opt.xyz``.
    """
    if (smiles is None) == (xyz is None):
        raise ValueError("Give exactly one of smiles= or xyz=")
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    if smiles is not None:
        from .pipeline import analyze  # xtb pre-optimisation
        pre = analyze(smiles, condense_h=False)
        xyz, charge = pre.xyz, pre.charge if charge is None else charge
    charge = 0 if charge is None else charge
    mol = G.mol_from_xyz(xyz, charge=charge)
    conf = mol.GetConformer()
    geom = "".join(
        f"  {a.GetSymbol():<2} {conf.GetAtomPosition(i).x:14.8f} {conf.GetAtomPosition(i).y:14.8f}"
        f" {conf.GetAtomPosition(i).z:14.8f}\n" for i, a in enumerate(mol.GetAtoms()))
    (outdir / "start.xyz").write_text(G.mol_to_xyz(mol, "FukuiMap start geometry"))

    ion_mult = multiplicity + 1 if multiplicity == 1 else multiplicity - 1
    extra = "CHELPG" if chelpg else ""
    from_file = "opt.xyz" if optimize else None
    written = []
    if optimize:
        (outdir / "opt.inp").write_text(_orca_block(
            f"{opt_method or method} TightOpt Freq", charge, multiplicity, geom, nprocs, maxcore,
            solvent, solvation_model, "", None))
        written.append(outdir / "opt.inp")
    jobs = {
        "neutral": (f"{method} TightSCF", charge, multiplicity),
        "anion": (f"UKS {method} TightSCF", charge - 1, ion_mult),
        "cation": (f"UKS {method} TightSCF", charge + 1, ion_mult),
    }
    for name, (kw, q, m) in jobs.items():
        p = outdir / f"{name}.inp"
        p.write_text(_orca_block(kw, q, m, geom, nprocs, maxcore, solvent, solvation_model, extra, from_file))
        written.append(p)

    opt_line = ('echo "optimising neutral ..."\n"$ORCA" opt.inp > opt.out\n' if optimize else "")
    run = outdir / "run_fukui.sh"
    run.write_text(_RUN_SCRIPT.format(opt_line=opt_line))
    run.chmod(0o755)
    written.append(run)
    return written
