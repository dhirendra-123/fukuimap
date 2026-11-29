"""Thin, dependency-free wrapper around the ``xtb`` command-line program.

Every calculation runs in its own temporary directory so that parallel
requests (e.g. several users of the web app) never clash on xtb's fixed
output file names (``charges``, ``xtbopt.xyz``, ``xtbrestart`` ...).
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np

__all__ = [
    "XTBError",
    "XTBNotFoundError",
    "XTBResult",
    "find_xtb",
    "run_xtb",
    "xtb_version",
]

_ENERGY_RE = re.compile(r"TOTAL ENERGY\s+(-?\d+\.\d+)\s+Eh")
_GAP_RE = re.compile(r"HOMO-LUMO GAP\s+(-?\d+\.\d+)\s+eV")
_VERSION_RE = re.compile(r"xtb version\s+(\S+)")

# Solvents supported by xtb's ALPB implicit solvation model.
ALPB_SOLVENTS = (
    "acetone", "acetonitrile", "aniline", "benzaldehyde", "benzene", "ch2cl2",
    "chcl3", "cs2", "dioxane", "dmf", "dmso", "ether", "ethylacetate", "furane",
    "hexandecane", "hexane", "methanol", "nitromethane", "octanol", "woctanol",
    "phenol", "toluene", "thf", "water",
)


class XTBNotFoundError(RuntimeError):
    """Raised when no xtb executable can be located."""


class XTBError(RuntimeError):
    """Raised when an xtb run fails or its output cannot be parsed."""


@dataclass
class XTBResult:
    """Parsed result of a single xtb run."""

    energy: float                 # total energy, Hartree
    charges: np.ndarray           # atomic partial charges (GFN Mulliken-type), e
    homo_lumo_gap: float | None   # eV
    optimized_xyz: str | None     # only for geometry optimisations
    stdout: str


def find_xtb(xtb_bin: str | os.PathLike | None = None) -> str:
    """Locate the xtb executable.

    Search order: explicit argument, ``$FUKUIMAP_XTB``, then ``$PATH``.
    """
    candidates = [xtb_bin, os.environ.get("FUKUIMAP_XTB"), shutil.which("xtb")]
    for cand in candidates:
        if cand and Path(cand).is_file() and os.access(cand, os.X_OK):
            return str(cand)
    raise XTBNotFoundError(
        "Could not find the xtb executable. Install it (e.g. "
        "`conda install -c conda-forge xtb`) or point FUKUIMAP_XTB at the binary."
    )


def _env(threads: int) -> dict[str, str]:
    env = os.environ.copy()
    env["OMP_NUM_THREADS"] = f"{threads},1"
    env["MKL_NUM_THREADS"] = str(threads)
    env.setdefault("OMP_STACKSIZE", "1G")
    env.setdefault("OMP_MAX_ACTIVE_LEVELS", "1")
    return env


def xtb_version(xtb_bin: str | None = None) -> str:
    exe = find_xtb(xtb_bin)
    out = subprocess.run([exe, "--version"], capture_output=True, text=True, timeout=30)
    m = _VERSION_RE.search(out.stdout + out.stderr)
    return m.group(1) if m else "unknown"


def run_xtb(
    xyz: str,
    *,
    charge: int = 0,
    uhf: int = 0,
    gfn: int = 2,
    solvent: str | None = None,
    optimize: bool = False,
    opt_level: str = "normal",
    extra_args: list[str] | None = None,
    xtb_bin: str | None = None,
    threads: int = 1,
    timeout: float = 900,
) -> XTBResult:
    """Run one xtb calculation on an XYZ-format geometry string.

    Parameters
    ----------
    xyz:      geometry in XYZ format (atom order is preserved by xtb).
    charge:   total molecular charge (``--chrg``).
    uhf:      number of unpaired electrons (``--uhf``).
    gfn:      GFN parametrisation (0, 1 or 2).
    solvent:  ALPB solvent name, or ``None`` for gas phase.
    optimize: run a geometry optimisation instead of a single point.
    """
    exe = find_xtb(xtb_bin)
    if gfn not in (0, 1, 2):
        raise ValueError("gfn must be 0, 1 or 2")
    if solvent is not None:
        solvent = solvent.lower()
        if solvent not in ALPB_SOLVENTS:
            raise ValueError(f"Unknown ALPB solvent {solvent!r}. Choose from {ALPB_SOLVENTS}")

    args = [exe, "mol.xyz", "--gfn", str(gfn), "--chrg", str(charge), "--uhf", str(uhf)]
    args += ["--opt", opt_level] if optimize else ["--sp"]
    if solvent:
        args += ["--alpb", solvent]
    args += list(extra_args or [])

    with tempfile.TemporaryDirectory(prefix="fukuimap_") as tmp:
        tmpdir = Path(tmp)
        (tmpdir / "mol.xyz").write_text(xyz)
        try:
            proc = subprocess.run(
                args, cwd=tmpdir, capture_output=True, text=True,
                timeout=timeout, env=_env(threads),
            )
        except subprocess.TimeoutExpired as exc:
            raise XTBError(f"xtb timed out after {timeout} s") from exc

        stdout = proc.stdout + proc.stderr
        if proc.returncode != 0 or "abnormal termination" in stdout:
            tail = "\n".join(stdout.strip().splitlines()[-15:])
            raise XTBError(f"xtb failed (exit code {proc.returncode}):\n{tail}")

        energies = _ENERGY_RE.findall(stdout)
        if not energies:
            raise XTBError("Could not find TOTAL ENERGY in xtb output")
        gaps = _GAP_RE.findall(stdout)

        charges_file = tmpdir / "charges"
        if not charges_file.exists():
            raise XTBError("xtb did not write a 'charges' file")
        charges = np.loadtxt(charges_file, ndmin=1)

        opt_xyz = None
        if optimize:
            opt_file = tmpdir / "xtbopt.xyz"
            if not opt_file.exists():
                raise XTBError("Geometry optimisation did not produce xtbopt.xyz")
            opt_xyz = opt_file.read_text()

    return XTBResult(
        energy=float(energies[-1]),
        charges=charges,
        homo_lumo_gap=float(gaps[-1]) if gaps else None,
        optimized_xyz=opt_xyz,
        stdout=stdout,
    )
