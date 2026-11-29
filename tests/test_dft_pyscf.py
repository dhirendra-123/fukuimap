"""PySCF DFT engine, including a cross-check of our Hirshfeld code against ORCA's."""

from pathlib import Path

import numpy as np
import pytest

pyscf = pytest.importorskip("pyscf")

from fukuimap import dft_pyscf as D  # noqa: E402
from fukuimap.orca import parse_orca_output  # noqa: E402

DATA = Path(__file__).parent / "data" / "orca"
WATER = "3\nwater\nO 0.000 0.000 0.117\nH 0.000 0.757 -0.469\nH 0.000 -0.757 -0.469\n"


def test_water_dft_fukui_and_cubes():
    r = D.analyze_dft(xyz=WATER, basis="def2-svp")
    q = r.atoms["q_N"]
    assert q.sum() == pytest.approx(0.0, abs=1e-6)
    assert -0.45 < q[0] < -0.2              # Hirshfeld O in water is about -0.3
    assert r.atoms["f_minus"].sum() == pytest.approx(1.0, abs=1e-6)
    assert r.top("f_minus", 1).atom.iloc[0] == "O1"   # lone pairs
    assert set(r.cubes) == {"f_plus", "f_minus", "dual"}
    header = r.cubes["f_minus"].splitlines()
    assert int(header[2].split()[0]) == 3   # atom count line
    assert "parr_minus" in r.available_kinds and "parr_plus" in r.available_kinds
    assert r.global_descriptors["IP_eV"] == pytest.approx(12.6, abs=1.0)


def test_hirshfeld_matches_orca():
    """Same molecule, geometry, functional (B3LYP/VWN5) and basis as ORCA's own output."""
    from pyscf import dft, gto

    o0 = parse_orca_output(DATA / "orca6_dvb_neutral.out.gz")
    oc = parse_orca_output(DATA / "orca6_dvb_cation.out.gz")
    atoms = list(zip(o0.elements, map(tuple, o0.coords)))
    m0 = gto.M(atom=atoms, unit="Angstrom", basis="sto-3g", charge=0, spin=0, verbose=0)
    mc = gto.M(atom=atoms, unit="Angstrom", basis="sto-3g", charge=1, spin=1, verbose=0)
    e0, dm0, _, _ = D._run_scf(m0, "b3lyp", None, False, 0)
    ec, dmc, sdmc, _ = D._run_scf(mc, "b3lyp", None, False, 0)
    assert (ec - e0) * 27.211386 == pytest.approx((oc.energy - o0.energy) * 27.211386, abs=0.01)
    g = dft.gen_grid.Grids(m0)
    g.level = 3
    g.build()
    pops = D.hirshfeld_populations(m0, [dm0, dmc, sdmc], g)
    f_ours = pops[0] - pops[1]
    f_orca = oc.charges["hirshfeld"] - o0.charges["hirshfeld"]
    assert np.abs(f_ours - f_orca).max() < 0.005
    assert np.abs(pops[2] - oc.spins["hirshfeld"]).max() < 0.02
    heavy = [i for i, e in enumerate(o0.elements) if e != "H"]
    assert set(np.argsort(-f_ours[heavy])[:2]) == set(np.argsort(-f_orca[heavy])[:2])


def test_unknown_solvent():
    with pytest.raises(ValueError):
        D.analyze_dft(xyz=WATER, basis="sto-3g", solvent="unobtainium", cubes=False)
