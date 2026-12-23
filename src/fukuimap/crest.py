"""Wrapper around CREST (Grimme group) for conformer ensembles.

CREST runs a metadynamics-based conformer search and returns the unique
conformers within an energy window, each optimised at the chosen level. Atom
order is preserved, so the conformers drop straight into the Fukui pipeline.
Install with ``conda install -c conda-forge crest`` or point ``FUKUIMAP_CREST``
at the binary.
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

from .xtb import ALPB_SOLVENTS

__all__ = ["CRESTError", "CRESTNotFoundError", "crest_version", "find_crest", "read_ensemble", "run_crest"]


class CRESTNotFoundError(RuntimeError):
    """Raised when no crest executable can be located."""


class CRESTError(RuntimeError):
    """Raised when a CREST run fails or its output cannot be read."""


def find_crest(crest_bin: str | os.PathLike | None = None) -> str:
    """Locate crest: explicit argument, ``$FUKUIMAP_CREST``, then ``$PATH``."""
    for cand in (crest_bin, os.environ.get("FUKUIMAP_CREST"), shutil.which("crest")):
        if cand and Path(cand).is_file() and os.access(cand, os.X_OK):
            return str(cand)
    raise CRESTNotFoundError(
        "Could not find the crest executable. Install it (`conda install -c conda-forge crest`) "
        "or point FUKUIMAP_CREST at the binary.")


def crest_version(crest_bin: str | None = None) -> str:
    exe = find_crest(crest_bin)
    out = subprocess.run([exe, "--version"], capture_output=True, text=True, timeout=60)
    m = re.search(r"Version\s+(\d+\.\d+(?:\.\d+)?)", out.stdout + out.stderr)
    return m.group(1) if m else "unknown"


def read_ensemble(text: str) -> list[tuple[str, float]]:
    """Split a multi-structure XYZ file (CREST style: energy on the comment line)
    into (xyz_block, energy_hartree) pairs, in file order."""
    lines = text.splitlines()
    out, i = [], 0
    while i < len(lines):
        if not lines[i].strip():
            i += 1
            continue
        n = int(lines[i].split()[0])
        comment = lines[i + 1]
        m = re.search(r"-?\d+\.\d+", comment)
        if m is None:
            raise CRESTError(f"no energy on XYZ comment line: {comment!r}")
        block = "\n".join([str(n), f"E = {m.group(0)}"] + lines[i + 2: i + 2 + n]) + "\n"
        out.append((block, float(m.group(0))))
        i += 2 + n
    return out


def run_crest(
    xyz: str,
    *,
    charge: int = 0,
    uhf: int = 0,
    solvent: str | None = None,
    level: str = "gfn2",
    quick: bool = True,
    energy_window: float = 3.0,
    threads: int = 1,
    crest_bin: str | None = None,
    timeout: float = 7200,
) -> list[tuple[str, float]]:
    """Conformer search with CREST. Returns [(xyz, energy_hartree), ...], lowest first.

    ``level``  "gfn2" (default; conformers optimised with GFN2-xTB) or "gfnff"
               (much faster force field; re-optimise with xtb afterwards).
    ``quick``  CREST's ``--quick`` mode (coarser search, several times faster).
    """
    exe = find_crest(crest_bin)
    if level not in ("gfn2", "gfnff", "gfn1"):
        raise ValueError("level must be 'gfn2', 'gfn1' or 'gfnff'")
    if solvent is not None and solvent not in ALPB_SOLVENTS:
        raise ValueError(f"Unknown ALPB solvent '{solvent}'")
    cmd = [exe, "start.xyz", f"--{level}", "--chrg", str(charge), "--uhf", str(uhf),
           "-T", str(threads), "--ewin", f"{energy_window:g}"]
    if quick:
        cmd.append("--quick")
    if solvent:
        cmd += ["--alpb", solvent]
    env = os.environ.copy()
    env["OMP_NUM_THREADS"] = str(threads)
    env.setdefault("OMP_STACKSIZE", "1G")
    with tempfile.TemporaryDirectory(prefix="fukuimap_crest_") as tmp:
        Path(tmp, "start.xyz").write_text(xyz)
        try:
            proc = subprocess.run(cmd, cwd=tmp, capture_output=True, text=True, timeout=timeout, env=env)
        except subprocess.TimeoutExpired as exc:
            raise CRESTError(f"CREST did not finish within {timeout:.0f} s") from exc
        log = proc.stdout + proc.stderr
        ens = Path(tmp, "crest_conformers.xyz")
        if proc.returncode != 0 or "CREST terminated normally" not in log or not ens.exists():
            tail = "\n".join(log.strip().splitlines()[-15:])
            raise CRESTError(f"CREST failed (exit code {proc.returncode}):\n{tail}")
        confs = read_ensemble(ens.read_text())
    if not confs:
        raise CRESTError("CREST returned no conformers")
    return sorted(confs, key=lambda c: c[1])
