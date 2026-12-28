import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import pandas as pd
import pytest

from mlrank.load import load_matches
from mlrank.simulate import simulate_reach
from mlrank.stats import death_threshold_test, death_vs_win, prob_better, time_block_table, win_rate_interval


def test_interval_contains_raw_rate():
    r = win_rate_interval(30, 50)
    assert r["bawah"] < 0.6 < r["atas"]


def test_interval_narrows_with_more_data():
    small = win_rate_interval(3, 5)
    big = win_rate_interval(300, 500)
    assert (big["atas"] - big["bawah"]) < (small["atas"] - small["bawah"])


def test_prob_better_symmetry():
    p = prob_better(60, 100, 40, 100)
    q = prob_better(40, 100, 60, 100)
    assert p > 0.95 and abs(p + q - 1) < 0.01


def test_simulation_monotonic_in_target():
    a = simulate_reach(30, 50, 25, days=30, matches_per_day=5, sims=3000)
    b = simulate_reach(30, 50, 100, days=30, matches_per_day=5, sims=3000)
    assert a >= b


def test_simulation_fair_coin_unlikely_big_target():
    assert simulate_reach(50, 100, 125, days=80, matches_per_day=5, sims=3000, use_posterior=False) < 0.05


def test_death_vs_win_refuses_small_data():
    df = load_matches()
    assert death_vs_win(df) is None


def test_death_vs_win_detects_effect():
    rng = np.random.default_rng(1)
    mati = rng.integers(0, 12, 400)
    p = 1 / (1 + np.exp(-(1.5 - 0.35 * mati)))
    df = pd.DataFrame({"mati": mati, "menang": (rng.random(400) < p).astype(int)})
    r = death_vs_win(df)
    assert r["odds_ratio_per_death"] < 1 and r["p_value"] < 0.01


def test_loader_columns():
    df = load_matches()
    assert {"menang", "kda", "kalah_beruntun_sebelum"} <= set(df.columns)
    assert df["kalah_beruntun_sebelum"].tolist()[:3] == [0, 0, 1]


def test_death_threshold_detects_clear_gap():
    df = pd.DataFrame({"mati": [1] * 20 + [9] * 20, "menang": [1] * 18 + [0] * 2 + [1] * 3 + [0] * 17})
    r = death_threshold_test(df, 4)
    assert r["wr_rendah"] > r["wr_tinggi"] and r["p_value"] < 0.001


def test_death_threshold_none_when_group_empty():
    df = pd.DataFrame({"mati": [8, 9], "menang": [0, 1]})
    assert death_threshold_test(df, 4) is None


def test_time_block_ignores_missing_hours():
    df = load_matches()
    tb = time_block_table(df)
    assert tb["n"].sum() == df["jam"].notna().sum()


def test_real_data_loads_and_is_consistent():
    df = load_matches()
    assert len(df) >= 16
    assert set(df["hasil"]) <= {"Menang", "Kalah"}
    assert (df["mati"] >= 0).all()
