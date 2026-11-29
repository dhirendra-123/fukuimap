"""End-to-end tests that call xtb. Skipped automatically if xtb is not installed."""

import re
import subprocess

import numpy as np
import pytest

import fukuimap as fm
from fukuimap.cli import main as cli_main

try:
    XTB = fm.find_xtb()
except fm.XTBNotFoundError:
    XTB = None

pytestmark = [pytest.mark.xtb, pytest.mark.skipif(XTB is None, reason="xtb not installed")]


def _xtb_reference(xyz: str, tmp_path, flag: str) -> str:
    (tmp_path / "ref.xyz").write_text(xyz)
    out = subprocess.run([XTB, "ref.xyz", "--gfn", "2", flag], cwd=tmp_path,
                         capture_output=True, text=True, check=True)
    return out.stdout


def test_matches_xtb_builtin_fukui(tmp_path):
    """Our finite-difference indices must equal xtb's own --vfukui output (GFN2, raw atoms)."""
    res = fm.analyze("C=CC=O", gfn=2, condense_h=False)
    stdout = _xtb_reference(res.xyz, tmp_path, "--vfukui")
    block = stdout.split("Fukui functions:")[1].splitlines()[2 : 2 + len(res.atoms)]
    ref = np.array([[float(x) for x in line.split()[1:4]] for line in block])
    ours = res.atoms[["f_plus", "f_minus", "f_zero"]].to_numpy()
    np.testing.assert_allclose(ours, ref, atol=2e-3)


def test_global_descriptors_match_xtb_vomega(tmp_path):
    res = fm.analyze("C=CC=O", gfn=2)
    stdout = _xtb_reference(res.xyz, tmp_path, "--vomega")
    ip = float(re.search(r"delta SCC IP \(eV\):\s+(-?\d+\.\d+)", stdout).group(1))
    ea = float(re.search(r"delta SCC EA \(eV\):\s+(-?\d+\.\d+)", stdout).group(1))
    omega = float(re.search(r"Global electrophilicity index \(eV\):\s+(-?\d+\.\d+)", stdout).group(1))
    g = res.global_descriptors
    assert g["IP_eV"] == pytest.approx(ip, abs=0.01)
    assert g["EA_eV"] == pytest.approx(ea, abs=0.01)
    assert g["electrophilicity_eV"] == pytest.approx(omega, abs=0.01)


def test_fukui_indices_sum_to_one():
    res = fm.analyze("CC(=O)Nc1ccccc1")
    assert res.atoms["f_plus"].sum() == pytest.approx(1.0, abs=1e-3)
    assert res.atoms["f_minus"].sum() == pytest.approx(1.0, abs=1e-3)
    assert res.sites["f_minus"].sum() == pytest.approx(1.0, abs=1e-3)  # condensing conserves


@pytest.mark.parametrize("smiles, kind, expected_idx", [
    ("c1ccc2[nH]ccc2c1", "f_minus", {6}),         # indole -> C3 (atom 7 in file order)
    ("C=CC=O", "f_plus", {0}),                     # acrolein -> beta carbon
    ("O=[N+]([O-])c1ccccc1", "f_minus", {5, 7}),   # nitrobenzene -> meta
])
def test_textbook_regioselectivity(smiles, kind, expected_idx):
    res = fm.analyze(smiles)
    carbons = res.sites[res.sites.element == "C"]
    top = carbons.sort_values(kind, ascending=False).iloc[0]
    assert int(top["index"]) in expected_idx


def test_xyz_input_and_charged_species():
    res = fm.analyze("COc1cc(C)ccc1[O-]")
    assert res.charge == -1 and res.multiplicity == 1
    again = fm.analyze(xyz=res.xyz, charge=-1)
    assert again.settings["optimize"] is False
    np.testing.assert_allclose(again.sites["f_minus"], res.sites["f_minus"], atol=1e-6)


def test_radical_parent():
    res = fm.analyze("[CH2]c1ccccc1")  # benzyl radical
    assert res.multiplicity == 2
    assert np.isfinite(res.sites["f_zero"]).all()


def test_cli_and_svg(tmp_path):
    svg, csv = tmp_path / "m.svg", tmp_path / "m.csv"
    assert cli_main(["c1ccncc1", "--svg", str(svg), "--csv", str(csv), "--kind", "dual"]) == 0
    assert svg.read_text().startswith("<?xml")
    assert csv.read_text().startswith("atom,")
    assert cli_main(["not_a_smiles"]) == 1


def test_3d_view_html():
    from fukuimap.viz import view_3d_html
    html = view_3d_html(fm.analyze("C=CC=O"), "f_plus")
    assert "3Dmol" in html
