"""Interactive report, result builder, batch mode and conformer ensembles."""

import json
import re

import numpy as np
import pytest
from rdkit import Chem

import fukuimap as fm
from fukuimap import geometry as G
from fukuimap.cli import main as cli_main
from fukuimap.report import render_report, report_data

try:
    fm.find_xtb()
    HAS_XTB = True
except fm.XTBNotFoundError:
    HAS_XTB = False
needs_xtb = pytest.mark.skipif(not HAS_XTB, reason="xtb not installed")


def _fake_result():
    mol = G.mol_from_smiles("C=CC=O")
    mol = G.embed_lowest_conformer(mol, n_confs=2)
    n = mol.GetNumAtoms()
    rng = np.random.default_rng(1)
    q0 = rng.normal(0, 0.1, n)
    q0 -= q0.mean()
    add = rng.random(n)
    add /= add.sum()
    return fm.build_result(mol, q_n=q0, q_n_plus_1=q0 - add, q_n_minus_1=None,
                           energies={"N": -10.0, "N+1": -10.02, "N-1": None},
                           charge=0, multiplicity=1, xyz=G.mol_to_xyz(mol), method="test", settings={})


def test_build_result_with_missing_ion():
    r = _fake_result()
    assert r.available_kinds == ["f_plus"]
    assert r.sites["f_minus"].isna().all()
    assert "EA_eV" in r.global_descriptors and "IP_eV" not in r.global_descriptors
    assert r.sites["f_plus"].sum() == pytest.approx(1.0)


def test_report_is_self_contained_and_valid():
    r = _fake_result()
    html = render_report(r)
    assert html.startswith("<!DOCTYPE html>") and "$3Dmol" in html
    assert "cdn.jsdelivr" not in html                       # works offline
    m = re.search(r"const D=(\{.*?\});\nconst \$=", html, re.S)
    data = json.loads(m.group(1).replace("<\\/", "</"))
    assert data["kinds"] == ["f_plus"] and len(data["atoms"]) == r.mol.GetNumAtoms()
    assert all(str(k) in data["coords2d"] for k in r.sites["index"])
    # H atoms point at their heavy parent
    for a in data["atoms"]:
        if a["el"] == "H":
            assert data["atoms"][a["parent"]]["heavy"]


def test_report_escapes_script_tags():
    r = _fake_result()
    r.smiles = "C</script><script>alert(1)</script>"
    html = render_report(r)
    assert "</script><script>alert(1)" not in html


def test_report_data_handles_nan():
    d = report_data(_fake_result())
    json.dumps(d)  # NaN would make this produce invalid JSON for browsers
    assert "NaN" not in json.dumps(d)


@needs_xtb
def test_ensemble_weights():
    r = fm.analyze("CCCC(=O)c1ccccc1", ensemble=6)
    w = r.settings["boltzmann_weights"]
    assert r.settings["conformers"] == len(w) >= 1
    assert sum(w) == pytest.approx(1.0, abs=1e-3)
    assert r.atoms["f_minus"].sum() == pytest.approx(1.0, abs=1e-3)


@needs_xtb
def test_global_indices_use_gfn2_energies():
    r = fm.analyze("C=CC=O")
    assert r.settings["gfn"] == 1 and r.settings["global_gfn"] == 2
    assert r.global_descriptors["IP_eV"] == pytest.approx(10.11, abs=0.5)   # exp. vertical IP


@needs_xtb
def test_batch_cli(tmp_path):
    src = tmp_path / "m.csv"
    src.write_text("name,smiles\nindole,c1ccc2[nH]ccc2c1\nbroken,C1CC\n")
    out, sites = tmp_path / "o.csv", tmp_path / "s.csv"
    assert cli_main(["batch", str(src), "-o", str(out), "--sites", str(sites), "--workers", "1"]) == 0
    text = out.read_text()
    assert "indole" in text and "C7" in text and "could not parse" in text
    assert sites.read_text().count("\n") > 5


@needs_xtb
def test_cli_html_report(tmp_path):
    html = tmp_path / "r.html"
    assert cli_main(["C=CC=O", "--html", str(html)]) == 0
    assert "$3Dmol" in html.read_text()


def test_cli_orca(tmp_path):
    from pathlib import Path
    d = Path(__file__).parent / "data" / "orca"
    html = tmp_path / "o.html"
    assert cli_main(["orca", str(d / "orca6_dvb_neutral.out.gz"), str(d / "orca6_dvb_cation.out.gz"),
                     "--html", str(html)]) == 0
    assert html.exists()


def test_cli_orca_inputs(tmp_path):
    xyz = tmp_path / "w.xyz"
    xyz.write_text("3\nwater\nO 0 0 0.117\nH 0 0.757 -0.469\nH 0 -0.757 -0.469\n")
    assert cli_main(["orca-inputs", "--xyz", str(xyz), "-o", str(tmp_path / "job")]) == 0
    assert (tmp_path / "job" / "cation.inp").exists()


def test_smiles_parity_for_report_2d():
    # every heavy atom gets a 2D coordinate even for charged species
    mol = G.embed_lowest_conformer(G.mol_from_smiles("COc1cc(C)ccc1[O-]"), n_confs=2)
    n = mol.GetNumAtoms()
    r = fm.build_result(mol, q_n=np.zeros(n), q_n_plus_1=np.zeros(n), q_n_minus_1=np.zeros(n),
                        energies={}, charge=-1, multiplicity=1, xyz=G.mol_to_xyz(mol), method="t", settings={})
    d = report_data(r)
    heavy = [a.GetIdx() for a in mol.GetAtoms() if a.GetAtomicNum() > 1]
    assert sorted(int(k) for k in d["coords2d"]) == heavy
    assert Chem.GetFormalCharge(mol) == -1
