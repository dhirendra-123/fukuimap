"""RDKit-side tests: no xtb needed."""

import pytest

from fukuimap import geometry as G

WATER_XYZ = """3
water
O 0.000 0.000 0.117
H 0.000 0.757 -0.469
H 0.000 -0.757 -0.469
"""


def test_bad_smiles_raises():
    with pytest.raises(ValueError):
        G.mol_from_smiles("C1CC")
    with pytest.raises(ValueError):
        G.mol_from_smiles("")


def test_multi_fragment_rejected():
    with pytest.raises(ValueError):
        G.mol_from_smiles("CCO.O")


def test_embedding_and_xyz_roundtrip():
    mol = G.embed_lowest_conformer(G.mol_from_smiles("CCO"), n_confs=3)
    xyz = G.mol_to_xyz(mol)
    assert xyz.splitlines()[0].strip() == str(mol.GetNumAtoms())
    mol2 = G.set_coordinates_from_xyz(mol, xyz)
    assert mol2.GetNumAtoms() == mol.GetNumAtoms()


def test_hydrogen_parents_and_labels():
    mol = G.mol_from_smiles("CO")  # C0 O1 H2 H3 H4 (on C) H5 (on O)
    parents = G.hydrogen_parents(mol)
    assert parents[:2] == [0, 1]
    assert parents[2:5] == [0, 0, 0]
    assert parents[5] == 1
    assert G.atom_labels(mol)[:2] == ["C1", "O2"]


def test_xyz_input_keeps_file_order():
    mol = G.mol_from_xyz(WATER_XYZ)
    assert [a.GetSymbol() for a in mol.GetAtoms()] == ["O", "H", "H"]
    assert G.hydrogen_parents(mol) == [0, 0, 0]


def test_xyz_without_header_lines():
    body = "\n".join(WATER_XYZ.strip().splitlines()[2:])
    assert G.mol_from_xyz(body).GetNumAtoms() == 3
