"""fukuimap — open, validated reactivity maps (Fukui functions, dual descriptor, Parr functions).

Engines
-------
* :func:`analyze`                 fast GFN-xTB route (seconds)
* :func:`fukuimap.dft_pyscf.analyze_dft`   DFT with Hirshfeld charges via PySCF (free)
* :func:`from_outputs`            DFT-level maps from your own ORCA, Gaussian or Q-Chem outputs
  (also :func:`from_orca_outputs`, :func:`from_gaussian_outputs`, :func:`from_qchem_outputs`)
* :func:`write_orca_inputs`, :func:`write_gaussian_inputs`, :func:`write_qchem_inputs`
                                  ready-to-run inputs for the three single points

All return a :class:`FukuiResult`; :func:`save_report` turns it into an
interactive HTML report.
"""

from .descriptors import condense_hydrogens, condensed_fukui, global_descriptors
from .gaussian import from_gaussian_outputs, parse_gaussian_output, write_gaussian_inputs
from .orca import from_orca_outputs, parse_orca_output, write_orca_inputs
from .pipeline import analyze
from .qchem import from_qchem_outputs, parse_qchem_output, write_qchem_inputs
from .qmoutputs import from_outputs, parse_output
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
    "from_gaussian_outputs",
    "from_orca_outputs",
    "from_outputs",
    "from_qchem_outputs",
    "global_descriptors",
    "parse_gaussian_output",
    "parse_orca_output",
    "parse_output",
    "parse_qchem_output",
    "render_report",
    "save_report",
    "write_gaussian_inputs",
    "write_orca_inputs",
    "write_qchem_inputs",
    "__version__",
]
