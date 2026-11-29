r"""Conceptual-DFT reactivity descriptors from finite differences.

All functions here are pure NumPy so they can be unit-tested without xtb.

Condensed Fukui functions (Yang & Mortier, JACS 1986, 108, 5708), using atomic
charges :math:`q_k` of the N, N+1 and N-1 electron systems at the *same*
geometry (vertical ionisation / attachment):

.. math::

    f_k^+ = q_k(N) - q_k(N+1)      \quad\text{(site attacked by a nucleophile)}

    f_k^- = q_k(N-1) - q_k(N)      \quad\text{(site attacked by an electrophile)}

    f_k^0 = \tfrac12 (f_k^+ + f_k^-) \quad\text{(radical attack)}

Dual descriptor (Morell, Grand & Toro-Labbé, JPCA 2005, 109, 205):
:math:`\Delta f_k = f_k^+ - f_k^-` — positive means electrophilic site,
negative means nucleophilic site.

Global descriptors (Parr, Szentpály & Liu, JACS 1999, 121, 1922), from vertical
ionisation potential (IP) and electron affinity (EA):

.. math::

    \mu = -\tfrac12 (IP + EA), \qquad \eta = IP - EA, \qquad
    S = 1/\eta, \qquad \omega = \mu^2 / (2\eta)
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

HARTREE_TO_EV = 27.211386245988

__all__ = [
    "HARTREE_TO_EV",
    "XTB_IPEA_SHIFT_EV",
    "condensed_fukui",
    "condense_hydrogens",
    "global_descriptors",
]


def condensed_fukui(
    q_n: Sequence[float], q_n_plus_1: Sequence[float], q_n_minus_1: Sequence[float]
) -> dict[str, np.ndarray]:
    """Condensed Fukui indices and the dual descriptor from atomic charges.

    Parameters
    ----------
    q_n:          charges of the parent (N-electron) system.
    q_n_plus_1:   charges of the anion-like (N+1 electron) system.
    q_n_minus_1:  charges of the cation-like (N-1 electron) system.
    """
    q0 = np.asarray(q_n, dtype=float)
    qa = np.asarray(q_n_plus_1, dtype=float)
    qc = np.asarray(q_n_minus_1, dtype=float)
    if not (q0.shape == qa.shape == qc.shape):
        raise ValueError("charge arrays must have identical shapes")
    f_plus = q0 - qa
    f_minus = qc - q0
    return {
        "f_plus": f_plus,
        "f_minus": f_minus,
        "f_zero": 0.5 * (f_plus + f_minus),
        "dual": f_plus - f_minus,
    }


def condense_hydrogens(values: Sequence[float], parent: Sequence[int]) -> np.ndarray:
    """Add each hydrogen's value onto the heavy atom it is bonded to.

    Mulliken-type populations put a sizeable share of the frontier density on
    hydrogens. Chemically, the question "which carbon reacts?" is about the C–H
    unit, so the H contribution is summed into its parent heavy atom. Heavy
    atoms keep their own index; hydrogen entries are set to zero.

    Parameters
    ----------
    values: per-atom values (length n_atoms).
    parent: for every atom, the index of the atom it should be condensed onto
            (itself for heavy atoms, the bonded heavy atom for hydrogens).
    """
    v = np.asarray(values, dtype=float)
    p = np.asarray(parent, dtype=int)
    if v.shape != p.shape:
        raise ValueError("values and parent must have the same length")
    out = np.zeros_like(v)
    np.add.at(out, p, v)
    return out


#: Empirical shift xtb itself applies to GFN1/GFN2 delta-SCC IPs and EAs
#: (printed by ``xtb --vipea``; Asgeirsson, Bauer & Grimme, Chem. Sci. 2017, 8, 4879).
XTB_IPEA_SHIFT_EV = 4.8455


def global_descriptors(
    e_n: float, e_n_plus_1: float, e_n_minus_1: float, ip_ea_shift_eV: float = 0.0
) -> dict[str, float]:
    """Global conceptual-DFT descriptors from three total energies (Hartree).

    ``ip_ea_shift_eV`` is subtracted from both the vertical IP and EA (use
    :data:`XTB_IPEA_SHIFT_EV` for GFN1/GFN2-xTB, which reproduces ``xtb --vomega``).
    The shift cancels in the hardness but matters for μ and ω.

    Returns values in eV (softness in 1/eV).
    """
    ip = (e_n_minus_1 - e_n) * HARTREE_TO_EV - ip_ea_shift_eV
    ea = (e_n - e_n_plus_1) * HARTREE_TO_EV - ip_ea_shift_eV
    mu = -0.5 * (ip + ea)
    eta = ip - ea
    if eta <= 0:
        raise ValueError(f"Non-positive chemical hardness ({eta:.3f} eV); check the calculations")
    return {
        "IP_eV": ip,
        "EA_eV": ea,
        "chemical_potential_eV": mu,
        "electronegativity_eV": -mu,
        "hardness_eV": eta,
        "softness_per_eV": 1.0 / eta,
        "electrophilicity_eV": mu * mu / (2.0 * eta),
    }
