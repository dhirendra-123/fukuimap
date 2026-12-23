"""CREST conformer ensembles (xtb and DFT engines) and DFT conformer averaging.

Tests that run CREST are skipped when the crest program is not installed
(`conda install -c conda-forge crest`, or set FUKUIMAP_CREST).
"""

import numpy as np
import pytest

import fukuimap as fm
from fukuimap import geometry as G
from fukuimap.crest import CRESTNotFoundError, find_crest, read_ensemble, run_crest
from fukuimap.dft_pyscf import analyze_dft
from fukuimap.xtb import XTBNotFoundError, find_xtb


def _have(find):
    try:
        find()
        return True
    except (CRESTNotFoundError, XTBNotFoundError):
        return False


def _have_pyscf():
    try:
        import pyscf  # noqa: F401
        return True
    except ImportError:
        return False


needs_crest = pytest.mark.skipif(not (_have(find_crest) and _have(find_xtb)), reason="crest/xtb not installed")
needs_pyscf = pytest.mark.skipif(not _have_pyscf(), reason="pyscf not installed")


def test_read_ensemble_parses_crest_xyz():
    text = ("3\n     -5.07054321\nO 0 0 0.117\nH 0 0.757 -0.469\nH 0 -0.757 -0.469\n"
            "3\n  -5.06900000  !some comment\nO 0 0 0.120\nH 0 0.750 -0.470\nH 0 -0.750 -0.470\n")
    confs = read_ensemble(text)
    assert [round(e, 5) for _, e in confs] == [-5.07054, -5.069]
    assert confs[1][0].splitlines()[2].startswith("O 0 0 0.120")


def test_missing_crest_has_install_hint(monkeypatch, tmp_path):
    monkeypatch.delenv("FUKUIMAP_CREST", raising=False)
    monkeypatch.setenv("PATH", str(tmp_path))
    with pytest.raises(CRESTNotFoundError, match="conda-forge crest"):
        find_crest()


@needs_crest
@pytest.mark.parametrize("level", ["gfn2", "gfnff"])
def test_run_crest_keeps_atom_order(level):
    mol = G.embed_lowest_conformer(G.mol_from_smiles("CCCO"))
    confs = run_crest(G.mol_to_xyz(mol), level=level, threads=2)
    assert len(confs) >= 2
    energies = [e for _, e in confs]
    assert energies == sorted(energies)
    for xyz, _ in confs:                       # same elements in the same order as the input
        elems = [ln.split()[0] for ln in xyz.splitlines()[2:]]
        assert elems == [a.GetSymbol() for a in mol.GetAtoms()]


@needs_crest
def test_analyze_with_crest_ensemble():
    r = fm.analyze("CCCO", conformers="crest", ensemble=10, threads=2)
    w = np.array(r.settings["boltzmann_weights"])
    assert r.settings["conformer_search"] == "crest" and r.settings["crest_found"] >= 2
    assert w.sum() == pytest.approx(1.0, abs=1e-3) and len(w) == r.settings["conformers"] >= 2
    assert r.sites["f_minus"].sum() == pytest.approx(1.0, abs=1e-6)
    assert "CREST" in r.method and "Boltzmann-averaged" in r.method
    assert list(r.sites.atom) == ["C1", "C2", "C3", "O4"]      # H folded onto heavy atoms, input order


@needs_crest
def test_crest_from_xyz_and_gfnff_reoptimisation():
    xyz = G.mol_to_xyz(G.embed_lowest_conformer(G.mol_from_smiles("CCO")))
    r = fm.analyze(xyz=xyz, conformers="crest", crest_level="gfnff", ensemble=5, threads=2)
    assert "GFNFF" in r.method and "re-optimised" in r.method
    assert r.settings["source"] == "xyz"


@needs_crest
@needs_pyscf
def test_dft_conformer_average_with_crest():
    r = analyze_dft("CCO", basis="sto-3g", conformers="crest", ensemble=4, cubes=True,
                                 threads=2)
    w = np.array(r.settings["boltzmann_weights"])
    assert len(w) == r.settings["conformers"] >= 2 and w.sum() == pytest.approx(1.0, abs=1e-3)
    assert "Boltzmann-averaged" in r.method and "DFT energies" in r.method
    assert r.sites["f_minus"].sum() == pytest.approx(1.0, abs=1e-6)
    assert set(r.cubes) == {"f_plus", "f_minus", "dual"}      # cubes of the lowest conformer


@needs_pyscf
def test_dft_ensemble_from_xyz_needs_crest():
    xyz = "3\nwater\nO 0 0 0.117\nH 0 0.757 -0.469\nH 0 -0.757 -0.469\n"
    with pytest.raises(ValueError, match="crest"):
        analyze_dft(xyz=xyz, ensemble=3)


@needs_pyscf
def test_dft_single_conformer_unchanged():
    """ensemble=1 keeps the original single-geometry path (one conformer, weight 1)."""
    xyz = "3\nwater\nO 0 0 0.117\nH 0 0.757 -0.469\nH 0 -0.757 -0.469\n"
    r = analyze_dft(xyz=xyz, basis="sto-3g", cubes=False)
    assert r.settings["conformers"] == 1 and r.settings["boltzmann_weights"] == [1.0]
