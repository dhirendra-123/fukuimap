"""fukuimap — open, validated reactivity maps (Fukui functions, dual descriptor, Parr functions).

Engines
-------
* :func:`analyze`                 fast GFN-xTB route (seconds)
* :func:`fukuimap.dft_pyscf.analyze_dft`   DFT with Hirshfeld charges via PySCF (free)
* :func:`from_orca_outputs`       DFT-level maps from your own ORCA calculations
* :func:`write_orca_inputs`       ready-to-run ORCA inputs for the three single points

All return a :class:`FukuiResult`; :func:`save_report` turns it into an
interactive HTML report.
"""

from .descriptors import condense_hydrogens, condensed_fukui, global_descriptors
from .orca import from_orca_outputs, parse_orca_output, write_orca_inputs
from .pipeline import analyze
from .report import render_report, save_report
from .results import KIND_INFO, FukuiResult, build_result
from .xtb import XTBError, XTBNotFoundError, find_xtb

__version__ = "0.2.0"

__all__ = [
    "KIND_INFO",
    "FukuiResult",
    "XTBError",
    "XTBNotFoundError",
    "analyze",
    "build_result",
    "condense_hydrogens",
    "condensed_fukui",
    "find_xtb",
    "from_orca_outputs",
    "global_descriptors",
    "parse_orca_output",
    "render_report",
    "save_report",
    "write_orca_inputs",
    "__version__",
]
