import numpy as np
import pandas as pd

from f1predict.monitor import psi
from f1predict.train import evaluation_gate

BASE = {"position_mae": 3.3, "spearman": 0.66}


def test_gate_passes_when_better_than_baseline():
    assert evaluation_gate({"position_mae": 3.2, "spearman": 0.69}, BASE, None)["passed"]


def test_gate_fails_when_worse_than_baseline():
    g = evaluation_gate({"position_mae": 3.4, "spearman": 0.69}, BASE, None)
    assert not g["passed"] and not g["checks"]["beats_grid_baseline"]


def test_gate_blocks_regression_vs_champion():
    g = evaluation_gate({"position_mae": 3.25, "spearman": 0.69}, BASE, {"position_mae": 3.1})
    assert not g["checks"]["no_regression_vs_champion"]


def test_psi_detects_shift():
    rng = np.random.default_rng(0)
    ref = pd.Series(rng.normal(0, 1, 5000))
    assert psi(ref, pd.Series(rng.normal(0, 1, 500))) < 0.1
    assert psi(ref, pd.Series(rng.normal(1.5, 1, 500))) > 0.25
