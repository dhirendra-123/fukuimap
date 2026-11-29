"""ORCA route, tested on real ORCA 5.0 / 6.0 outputs (cclib test suite, BSD-3)."""

import gzip
from pathlib import Path

import numpy as np
import pytest

import fukuimap as fm
from fukuimap.orca import parse_orca_output, write_orca_inputs

DATA = Path(__file__).parent / "data" / "orca"
N6, C6 = DATA / "orca6_dvb_neutral.out.gz", DATA / "orca6_dvb_cation.out.gz"
N5, C5 = DATA / "orca5_dvb_neutral.out.gz", DATA / "orca5_dvb_cation.out.gz"


@pytest.mark.parametrize("path, charge, mult", [(N6, 0, 1), (C6, 1, 2), (N5, 0, 1), (C5, 1, 2)])
def test_parse_real_outputs(path, charge, mult):
    o = parse_orca_output(path)
    assert (o.charge, o.multiplicity) == (charge, mult)
    assert o.n_atoms == 20 and o.terminated_normally
    assert {"hirshfeld", "mulliken", "loewdin"} <= set(o.charges)
    for scheme, q in o.charges.items():
        assert q.sum() == pytest.approx(charge, abs=2e-3), scheme
    if mult == 2:
        assert o.spins["hirshfeld"].sum() == pytest.approx(1.0, abs=2e-3)
        assert o.s2 == pytest.approx(0.778, abs=0.01) and o.s2_ideal == pytest.approx(0.75)
    assert o.energy < -380


def test_parse_from_text_and_plain_file(tmp_path):
    text = gzip.open(N6, "rt").read()
    plain = tmp_path / "neutral.out"
    plain.write_text(text)
    a, b = parse_orca_output(text), parse_orca_output(plain)
    np.testing.assert_allclose(a.charges["hirshfeld"], b.charges["hirshfeld"])


def test_f_minus_from_orca_and_order_independence():
    r1 = fm.from_orca_outputs(N6, C6)
    r2 = fm.from_orca_outputs(C6, N6)
    np.testing.assert_allclose(r1.sites["f_minus"], r2.sites["f_minus"])
    assert r1.available_kinds == ["f_minus", "parr_minus"]
    # electrophiles add to the terminal vinyl CH2 (benzylic cation): atoms 15/16
    assert set(r1.top("f_minus", 2).atom) == {"C15", "C16"}
    assert set(r1.top("parr_minus", 2).atom) == {"C15", "C16"}
    assert r1.sites["f_minus"].sum() == pytest.approx(1.0, abs=2e-3)
    assert r1.global_descriptors["IP_eV"] == pytest.approx(6.07, abs=0.01)


def test_orca5_and_orca6_agree():
    a, b = fm.from_orca_outputs(N5, C5), fm.from_orca_outputs(N6, C6)
    np.testing.assert_allclose(a.sites["f_minus"], b.sites["f_minus"], atol=1e-3)


@pytest.mark.parametrize("scheme", ["mulliken", "loewdin"])
def test_other_schemes(scheme):
    r = fm.from_orca_outputs(N6, C6, scheme=scheme)
    assert r.sites["f_minus"].sum() == pytest.approx(1.0, abs=2e-3)


def test_missing_scheme_gives_helpful_error():
    with pytest.raises(ValueError, match="CHELPG"):
        fm.from_orca_outputs(N6, C6, scheme="chelpg")


def test_non_vertical_geometry_rejected(tmp_path):
    text = gzip.open(C6, "rt").read().replace("  C     -1.415253    0.230222", "  C     -1.515253    0.230222")
    bad = tmp_path / "cation_moved.out"
    bad.write_text(text)
    with pytest.raises(ValueError, match="vertical"):
        fm.from_orca_outputs(N6, bad)


def test_three_files_identified_by_charge(tmp_path):
    # Build a mock anion from the neutral output (charge -1, mult 2): checks the bookkeeping only.
    text = gzip.open(N6, "rt").read()
    text = text.replace("Charge          ....    0", "Charge          ....   -1")
    text = text.replace("Mult            ....    1", "Mult            ....    2")
    anion = tmp_path / "anion.out"
    anion.write_text(text)
    r = fm.from_orca_outputs(anion, C6, N6)
    assert set(r.available_kinds) >= {"f_plus", "f_minus", "f_zero", "dual"}
    assert np.allclose(r.sites["f_plus"], 0, atol=1e-9)  # identical charges -> f+ = 0


def test_not_an_orca_file(tmp_path):
    p = tmp_path / "x.out"
    p.write_text("hello\nworld\n")
    with pytest.raises(ValueError):
        parse_orca_output(p)


def test_write_inputs_from_xyz(tmp_path):
    xyz = "3\nwater\nO 0 0 0.117\nH 0 0.757 -0.469\nH 0 -0.757 -0.469\n"
    files = write_orca_inputs(tmp_path, xyz=xyz, method="PBE0 D4 def2-SVP", solvent="water",
                              solvation_model="SMD", nprocs=2)
    names = {f.name for f in files}
    assert names == {"neutral.inp", "anion.inp", "cation.inp", "run_fukui.sh"}
    neutral = (tmp_path / "neutral.inp").read_text()
    anion = (tmp_path / "anion.inp").read_text()
    cation = (tmp_path / "cation.inp").read_text()
    assert "* xyz 0 1" in neutral and "* xyz -1 2" in anion and "* xyz 1 2" in cation
    assert "UKS" in anion and "UKS" in cation and "UKS" not in neutral
    assert "print[p_hirshfeld] 1" in neutral and "SMDsolvent" in neutral and "CHELPG" in anion
    assert (tmp_path / "run_fukui.sh").stat().st_mode & 0o111


def test_write_inputs_with_optimisation(tmp_path):
    xyz = "3\nwater\nO 0 0 0.117\nH 0 0.757 -0.469\nH 0 -0.757 -0.469\n"
    write_orca_inputs(tmp_path, xyz=xyz, optimize=True)
    assert "TightOpt Freq" in (tmp_path / "opt.inp").read_text()
    assert "* xyzfile -1 2 opt.xyz" in (tmp_path / "anion.inp").read_text()
    assert "opt.inp > opt.out" in (tmp_path / "run_fukui.sh").read_text()
