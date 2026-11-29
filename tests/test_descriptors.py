"""Pure-NumPy tests: no xtb needed."""

import numpy as np
import pytest

from fukuimap.descriptors import (
    HARTREE_TO_EV,
    XTB_IPEA_SHIFT_EV,
    condense_hydrogens,
    condensed_fukui,
    global_descriptors,
)


def test_condensed_fukui_definitions():
    q0 = np.array([0.10, -0.30, 0.20])
    qa = np.array([-0.20, -0.50, 0.00])   # N+1: one extra electron spread over atoms
    qc = np.array([0.40, -0.10, 0.40])    # N-1: one electron removed
    f = condensed_fukui(q0, qa, qc)
    np.testing.assert_allclose(f["f_plus"], q0 - qa)
    np.testing.assert_allclose(f["f_minus"], qc - q0)
    np.testing.assert_allclose(f["f_zero"], 0.5 * (f["f_plus"] + f["f_minus"]))
    np.testing.assert_allclose(f["dual"], f["f_plus"] - f["f_minus"])


def test_fukui_sums_to_one_for_unit_charge_change():
    rng = np.random.default_rng(0)
    q0 = rng.normal(size=8)
    q0 -= q0.mean()                                   # neutral
    add = rng.random(8)
    add /= add.sum()                                  # +1 electron
    rem = rng.random(8)
    rem /= rem.sum()                                  # -1 electron
    f = condensed_fukui(q0, q0 - add, q0 + rem)
    assert f["f_plus"].sum() == pytest.approx(1.0)
    assert f["f_minus"].sum() == pytest.approx(1.0)
    assert f["dual"].sum() == pytest.approx(0.0, abs=1e-12)


def test_shape_mismatch_raises():
    with pytest.raises(ValueError):
        condensed_fukui([0, 0], [0, 0, 0], [0, 0])


def test_condense_hydrogens_moves_h_onto_parent():
    # C0 with H2, H3 ; O1 with H4
    values = np.array([0.10, 0.20, 0.05, 0.05, 0.30])
    parent = [0, 1, 0, 0, 1]
    out = condense_hydrogens(values, parent)
    np.testing.assert_allclose(out, [0.20, 0.50, 0.0, 0.0, 0.0])
    assert out.sum() == pytest.approx(values.sum())


def test_global_descriptors_known_numbers():
    # IP = 10 eV, EA = 1 eV  ->  mu = -5.5, eta = 9, omega = 30.25/18
    e_n = 0.0
    e_cation = 10.0 / HARTREE_TO_EV
    e_anion = -1.0 / HARTREE_TO_EV
    g = global_descriptors(e_n, e_anion, e_cation)
    assert g["IP_eV"] == pytest.approx(10.0)
    assert g["EA_eV"] == pytest.approx(1.0)
    assert g["chemical_potential_eV"] == pytest.approx(-5.5)
    assert g["hardness_eV"] == pytest.approx(9.0)
    assert g["softness_per_eV"] == pytest.approx(1 / 9)
    assert g["electrophilicity_eV"] == pytest.approx(30.25 / 18)


def test_ipea_shift_leaves_hardness_unchanged():
    args = (0.0, -1.0 / HARTREE_TO_EV, 10.0 / HARTREE_TO_EV)
    a = global_descriptors(*args)
    b = global_descriptors(*args, ip_ea_shift_eV=XTB_IPEA_SHIFT_EV)
    assert b["hardness_eV"] == pytest.approx(a["hardness_eV"])
    assert b["IP_eV"] == pytest.approx(10.0 - XTB_IPEA_SHIFT_EV)


def test_negative_hardness_raises():
    with pytest.raises(ValueError):
        global_descriptors(0.0, 1.0, -1.0)
