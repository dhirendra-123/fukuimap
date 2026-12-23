"""Gaussian and Q-Chem routes, tested on real outputs (cclib test suite, BSD-3).

Same molecule and level as the ORCA files (divinylbenzene, B3LYP/STO-3G, neutral and radical
cation at one geometry), so the three programs are also checked against each other.
"""

import gzip
from pathlib import Path

import numpy as np
import pytest

import fukuimap as fm
from fukuimap.cli import main
from fukuimap.qmoutputs import detect_program, max_deviation, parse_output

DATA = Path(__file__).parent / "data"
GN, GC = DATA / "gaussian" / "g16_dvb_neutral.log.gz", DATA / "gaussian" / "g16_dvb_cation.log.gz"
QN, QC = DATA / "qchem" / "qchem54_dvb_neutral.out.gz", DATA / "qchem" / "qchem54_dvb_cation.out.gz"
ON, OC = DATA / "orca" / "orca6_dvb_neutral.out.gz", DATA / "orca" / "orca6_dvb_cation.out.gz"


def _text(path):
    return gzip.open(path, "rt").read()


# ------------------------------------------------------------------ parsing real files

@pytest.mark.parametrize("path, charge, mult", [(GN, 0, 1), (GC, 1, 2)])
def test_parse_gaussian(path, charge, mult):
    o = fm.parse_gaussian_output(path)
    assert (o.program, o.charge, o.multiplicity) == ("gaussian", charge, mult)
    assert o.n_atoms == 20 and o.terminated_normally
    assert o.version == "16 Rev. A.03" and o.level == "B3LYP/STO-3G"
    assert o.charges["mulliken"].sum() == pytest.approx(charge, abs=1e-4)
    if mult == 2:
        assert o.spins["mulliken"].sum() == pytest.approx(1.0, abs=1e-4)
        assert o.s2 == pytest.approx(0.7778) and o.s2_ideal == pytest.approx(0.75)
    assert o.energy < -382


@pytest.mark.parametrize("path, charge, mult", [(QN, 0, 1), (QC, 1, 2)])
def test_parse_qchem(path, charge, mult):
    o = fm.parse_qchem_output(path)
    assert (o.program, o.charge, o.multiplicity) == ("qchem", charge, mult)
    assert o.n_atoms == 20 and o.terminated_normally
    assert o.version == "5.4.1" and o.level == "B3LYP/STO-3G"
    assert {"mulliken", "hirshfeld", "cm5", "chelpg"} <= set(o.charges)
    for scheme, q in o.charges.items():
        assert q.sum() == pytest.approx(charge, abs=2e-3), scheme
    if mult == 2:
        assert o.spins["mulliken"].sum() == pytest.approx(1.0, abs=1e-4)
        assert o.s2 == pytest.approx(0.7695, abs=1e-4)


def test_qchem_skips_mislabelled_table():
    # This Q-Chem file prints a second "ChElPG" table (per-orbital data, sums far from the
    # total charge). The parser must keep the real one.
    o = fm.parse_qchem_output(QC)
    assert o.charges["chelpg"][0] == pytest.approx(0.294424)


@pytest.mark.parametrize("path, prog", [(GN, "gaussian"), (QN, "qchem"), (ON, "orca")])
def test_detect_program(path, prog):
    assert detect_program(_text(path)) == prog
    assert parse_output(path).program == prog


# ------------------------------------------------------------------ Fukui from outputs

def test_gaussian_reoriented_geometry_is_accepted():
    n, c = fm.parse_gaussian_output(GN), fm.parse_gaussian_output(GC)
    assert np.abs(n.coords - c.coords).max() > 0.2          # Gaussian rotated one of them
    assert max_deviation(n.coords, c.coords) < 1e-3         # same geometry after superposition
    r = fm.from_gaussian_outputs(GC, GN, scheme="mulliken")
    assert r.sites["f_minus"].sum() == pytest.approx(1.0, abs=1e-3)
    assert r.available_kinds == ["f_minus", "parr_minus"]
    assert r.warnings == []


def test_three_programs_agree():
    o_mul = np.sort(fm.from_orca_outputs(ON, OC, scheme="mulliken").sites["f_minus"])
    g_mul = np.sort(fm.from_gaussian_outputs(GN, GC, scheme="mulliken").sites["f_minus"])
    np.testing.assert_allclose(o_mul, g_mul, atol=1e-3)
    o_hir = np.sort(fm.from_orca_outputs(ON, OC).sites["f_minus"])
    q_hir = np.sort(fm.from_qchem_outputs(QN, QC).sites["f_minus"])
    np.testing.assert_allclose(o_hir, q_hir, atol=5e-3)


def test_qchem_top_sites_are_terminal_vinyl_carbons():
    r = fm.from_qchem_outputs(QN, QC)
    top = r.top("f_minus", 2)
    assert top["f_minus"].iloc[0] == pytest.approx(top["f_minus"].iloc[1])
    # the two top atoms carry two H each (=CH2)
    assert set(r.sites.set_index("atom").loc[list(top.atom), "n_H"]) == {2}


def test_programs_cannot_be_mixed():
    with pytest.raises(ValueError, match="one program"):
        fm.from_outputs(ON, GC, scheme="mulliken")


def test_missing_scheme_message_names_the_keyword():
    with pytest.raises(ValueError, match="pop=hirshfeld"):
        fm.from_gaussian_outputs(GN, GC)
    with pytest.raises(ValueError, match="ESP_CHARGES"):
        fm.from_qchem_outputs(QN, QC, scheme="mk")


def test_gaussian_non_vertical_rejected(tmp_path):
    text = _text(GC)
    i = text.rfind(" Input orientation:")
    j = text.index("\n      1  ", i) + 1
    line_end = text.index("\n", j)
    fields = text[j:line_end].split()
    moved = text[j:line_end].replace(fields[3], f"{float(fields[3]) + 0.1:.6f}", 1)
    bad = tmp_path / "cation_moved.log"
    bad.write_text(text[:j] + moved + text[line_end:])
    with pytest.raises(ValueError, match="vertical"):
        fm.from_gaussian_outputs(GN, bad, scheme="mulliken")


# ------------------------------------------------------------------ table formats not in the real files

_G_HIRSH = """ Hirshfeld charges, spin densities, dipoles, and CM5 charges using IRadAn=      4:
              Q-H        S-H        Dx         Dy         Dz        Q-CM5
{rows}
       Tot   {tot:.6f}   1.000000   0.000000   0.000000   0.000000   {tot:.6f}
"""
_G_ESP = """ Generate Potential Derived Charges using the Breneman model, NDens= 1.
 ESP charges:
               1
{rows}
 Sum of ESP charges =   {tot:.5f}
"""


def test_gaussian_hirshfeld_cm5_and_chelpg_tables(tmp_path):
    """Excerpts in the layout Gaussian 16 prints for pop=hirshfeld and pop=chelpg, appended to
    the real cation output (the tables themselves are not in the cclib files)."""
    base = fm.parse_gaussian_output(GC)
    n = base.n_atoms
    qh = np.full(n, 1.0 / n)
    sh = np.r_[np.full(n - 1, 0.0), 1.0]
    qcm5 = qh + np.linspace(-0.01, 0.01, n) - np.linspace(-0.01, 0.01, n).mean()
    rows = "\n".join(f"{i + 1:6d}  {e:<2} {qh[i]:10.6f} {sh[i]:10.6f}   0.000000   0.000000   0.000000 "
                     f"{qcm5[i]:10.6f}" for i, e in enumerate(base.elements))
    esp = "\n".join(f"{i + 1:6d}  {e:<2} {qh[i]:10.6f}" for i, e in enumerate(base.elements))
    text = _text(GC).replace(" Normal termination of Gaussian",
                             _G_HIRSH.format(rows=rows, tot=1.0) + _G_ESP.format(rows=esp, tot=1.0)
                             + " Normal termination of Gaussian", 1)
    o = fm.parse_gaussian_output(text)
    np.testing.assert_allclose(o.charges["hirshfeld"], qh, atol=1e-6)
    np.testing.assert_allclose(o.charges["cm5"], qcm5, atol=1e-6)
    np.testing.assert_allclose(o.spins["hirshfeld"], sh, atol=1e-6)
    np.testing.assert_allclose(o.charges["chelpg"], qh, atol=1e-6)


# ------------------------------------------------------------------ input writers

XYZ = "3\nwater\nO 0 0 0.117\nH 0 0.757 -0.469\nH 0 -0.757 -0.469\n"


def test_write_gaussian_inputs(tmp_path):
    files = fm.write_gaussian_inputs(tmp_path, xyz=XYZ, solvent="water", nprocs=2)
    assert {f.name for f in files} == {"neutral.gjf", "anion.gjf", "cation.gjf", "run_fukui.sh"}
    neutral, anion, cation = ((tmp_path / f"{n}.gjf").read_text() for n in ("neutral", "anion", "cation"))
    assert "#p B3LYP/def2TZVP" in neutral and "#p UB3LYP/def2TZVP" in anion
    assert "pop=hirshfeld" in cation and "nosymm" in cation and "scrf=(smd,solvent=water)" in neutral
    assert "\n0 1\n O " in neutral and "\n-1 2\n O " in anion and "\n1 2\n O " in cation
    assert neutral.endswith("\n\n")                          # Gaussian needs the blank line
    assert (tmp_path / "run_fukui.sh").stat().st_mode & 0o111


def test_write_gaussian_inputs_with_optimisation(tmp_path):
    fm.write_gaussian_inputs(tmp_path, xyz=XYZ, optimize=True)
    assert "opt freq" in (tmp_path / "opt.gjf").read_text()
    anion = (tmp_path / "anion.gjf").read_text()
    assert "%oldchk=opt.chk" in anion and "geom=check" in anion and " O " not in anion
    assert "opt.gjf > opt.log" in (tmp_path / "run_fukui.sh").read_text()


def test_write_qchem_inputs(tmp_path):
    files = fm.write_qchem_inputs(tmp_path, xyz=XYZ, solvent="water")
    assert {f.name for f in files} == {"neutral.inp", "anion.inp", "cation.inp", "run_fukui.sh"}
    neutral, anion = (tmp_path / "neutral.inp").read_text(), (tmp_path / "anion.inp").read_text()
    assert "$molecule\n 0 1\n" in neutral and "$molecule\n -1 2\n" in anion
    assert "hirshfeld     true" in neutral and "chelpg        true" in neutral
    assert "unrestricted  true" in anion and "unrestricted" not in neutral
    assert "solvent_method smd" in neutral and "$smx\n   solvent water" in neutral


# ------------------------------------------------------------------ CLI

def test_cli_gaussian_and_qchem(tmp_path, capsys):
    assert main(["gaussian", str(GN), str(GC), "--scheme", "mulliken", "--csv", str(tmp_path / "g.csv")]) == 0
    assert "Gaussian 16" in capsys.readouterr().out
    assert main(["qchem", str(QC), str(QN), "--html", str(tmp_path / "q.html")]) == 0
    assert (tmp_path / "q.html").stat().st_size > 10000
    assert main(["qchem", str(GN), str(GC)]) == 1                    # wrong program -> clean error
    assert main(["gaussian-inputs", "--xyz", str(_xyz(tmp_path)), "-o", str(tmp_path / "g")]) == 0
    assert main(["qchem-inputs", "--xyz", str(_xyz(tmp_path)), "-o", str(tmp_path / "q")]) == 0


def _xyz(tmp_path):
    p = tmp_path / "water.xyz"
    p.write_text(XYZ)
    return p
