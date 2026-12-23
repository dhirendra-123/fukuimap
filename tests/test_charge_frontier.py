"""Experimental charge + frontier score and the statistics used to evaluate it."""

import sys
from pathlib import Path

import numpy as np
import pytest

import fukuimap as fm
from fukuimap.cli import main

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT / "benchmark" / "charge_frontier"))
import analyse  # noqa: E402

DATA = Path(__file__).parent / "data" / "orca"
N6, C6 = DATA / "orca6_dvb_neutral.out.gz", DATA / "orca6_dvb_cation.out.gz"


def test_lambda_zero_is_plain_fukui_and_sign_convention():
    r = fm.from_orca_outputs(N6, C6)
    cf0, cf1 = r.charge_frontier(0.0), r.charge_frontier(0.5)
    np.testing.assert_allclose(cf0["cf_minus"], r.sites["f_minus"])
    np.testing.assert_allclose(cf1["cf_minus"], r.sites["f_minus"] - 0.5 * r.sites["q_N"])
    assert cf1["cf_plus"].isna().all()                # no anion given -> no f+


def test_cli_adds_columns(tmp_path, capsys):
    out = tmp_path / "s.csv"
    assert main(["orca", str(N6), str(C6), "--charge-frontier", "0.3", "--csv", str(out)]) == 0
    assert "lambda = 0.3" in capsys.readouterr().out
    assert "cf_minus" in out.read_text().splitlines()[0]


def test_top_site_signs():
    case = {"kind": "f_minus", "idx": [0, 1], "f": np.array([0.20, 0.19]), "q": np.array([0.10, -0.10]),
            "obs": {1}}
    assert analyse.top_site(case, 0.0) == 0             # plain f- picks site 0
    assert analyse.top_site(case, 0.5) == 1             # the negative site wins once charge counts
    case_plus = {**case, "kind": "f_plus"}
    assert analyse.top_site(case_plus, 0.5) == 0        # nucleophiles prefer the positive site


def test_mcnemar_exact():
    a = np.array([True] * 10 + [False] * 10)
    b = np.array([True] * 10 + [True] * 2 + [False] * 8)
    n01, n10, p = analyse.mcnemar_exact(a, b)
    assert (n01, n10) == (0, 2) and p == pytest.approx(0.5)
    assert analyse.mcnemar_exact(a, a)[2] == 1.0
