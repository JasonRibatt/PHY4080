"""Everything about the inputs: paths, classes, excluded columns, loading, locked splits and feature sets.
Imported by train.py and evaluate.py; does nothing when run on its own."""
import json
import os

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

# ---------------------------------------------------------------- paths
ROOT = os.path.dirname(os.path.abspath(__file__))
DATA = os.environ.get("DATA_DIR", os.path.join(ROOT, "data"))
OUT = os.environ.get("OUT_DIR", os.path.join(ROOT, "outputs"))

GRID_META = os.path.join(DATA, "pilot_3body_metadata.csv")      # 15,625-run (a_out, e_out, phase) grid
GRID_TRAJ = os.path.join(DATA, "pilot_3body_trajectories.npz")
TEST_STD = os.path.join(DATA, "test_standard_metadata.csv")     # 2,000 off-grid runs, one realization each
TEST_ENS = os.path.join(DATA, "test_ensemble_metadata.csv")     # same runs, K=5 phase-nudged votes
TEST_TRAJ = os.path.join(DATA, "test_trajectories.npz")

# ---------------------------------------------------------------- labels and columns
SEED = 42
CLASSES = ["Ejection", "Survived", "Collision"]
CLASS_TO_ID = {c: i for i, c in enumerate(CLASSES)}

# Never used as model inputs: outcome-derived or computed after t=0.
LEAKY_COLS = {"rel_dE", "traj_complete", "ma_ratio_final", "ma_thresh_final", "exchange", "label",
              "standard_label", "agreement_fraction", "votes_Survived", "votes_Ejection",
              "votes_Collision", "votes_Unresolved"}
META_ONLY = {"init_overlapping", "r_peri_init", "ma_ratio_init", "ma_thresh_init"}  # analysis / MA baseline only

# Held-out contiguous (a_out, e_out) blocks of the grid, removed before the train/val split (inclusive bounds).
# Each straddles one decision boundary of the outcome map.
HELDOUT_BLOCKS = {
    "block_ES": {"a_out": (1.60, 2.10), "e_out": (0.20, 0.40)},   # Ejection <-> Survived
    "block_EC": {"a_out": (0.95, 1.30), "e_out": (0.50, 0.75)},   # Ejection <-> Collision
}
VAL_FRACTION = 0.15   # grid minus blocks -> 85% train / 15% val; the off-grid standard set is the test set


# ---------------------------------------------------------------- loading
def _load_traj(path):
    # only the float 'trajectories' array is read; pickled label arrays are never loaded
    with np.load(path, allow_pickle=False) as z:
        return z["trajectories"]


def load_grid():
    df = pd.read_csv(GRID_META).sort_values("run_id").reset_index(drop=True)
    assert (df.run_id.values == np.arange(len(df))).all(), "grid run_id must be 0..N-1"
    traj = _load_traj(GRID_TRAJ)
    assert len(traj) == len(df), f"grid trajectories {len(traj)} != metadata rows {len(df)}"
    return df, traj


def load_test():
    std = pd.read_csv(TEST_STD).sort_values("run_id").reset_index(drop=True)
    ens = pd.read_csv(TEST_ENS).sort_values("run_id").reset_index(drop=True)
    traj = _load_traj(TEST_TRAJ)
    assert len(std) == len(ens) == len(traj)
    for c in ["run_id", "a_out", "e_out", "phase_out"]:
        assert np.allclose(std[c].values, ens[c].values), f"standard/ensemble rows misaligned on {c}"
    assert (std.label.values == ens.standard_label.values).all(), "standard labels differ between files"
    return std, ens, traj


# ---------------------------------------------------------------- splits
def heldout_mask(df):
    m = np.zeros(len(df), bool)
    for b in HELDOUT_BLOCKS.values():
        (a0, a1), (e0, e1) = b["a_out"], b["e_out"]
        m |= df.a_out.between(a0, a1).values & df.e_out.between(e0, e1).values
    return m


def block_of(df, idx):
    """For rows idx of df: {block name: boolean mask of rows inside that block}."""
    out = {}
    for name, b in HELDOUT_BLOCKS.items():
        (a0, a1), (e0, e1) = b["a_out"], b["e_out"]
        a, e = df.a_out.values[idx], df.e_out.values[idx]
        out[name] = (a >= a0) & (a <= a1) & (e >= e0) & (e <= e1)
    return out


def make_splits(df):
    """Locked grid splits as arrays of run_id. Deterministic given SEED."""
    resolved = df.label.isin(CLASSES).values
    block = heldout_mask(df)
    pool = np.where(resolved & ~block)[0]
    tr, va = train_test_split(pool, test_size=VAL_FRACTION, stratify=df.label.values[pool], random_state=SEED)
    return {"train": np.sort(tr), "val": np.sort(va),
            "heldout_block": np.where(resolved & block)[0],
            "grid_unresolved": np.where(df.label.values == "Unresolved")[0]}


def save_splits(splits, path):
    np.savez(path, **splits)
    with open(path.replace(".npz", ".json"), "w") as f:
        json.dump({k: v.tolist() for k, v in splits.items()}, f)


def encode(labels):
    return np.array([CLASS_TO_ID[l] for l in labels])


# ---------------------------------------------------------------- feature sets
# Each builder takes (metadata, trajectories [N, 20, 12]) and returns (X, feature_names, valid_mask).
# valid_mask marks rows whose features are all finite, so NaN-padded (post-collision) trajectories
# are dropped rather than imputed. Outcome-derived columns are never read.
IC_COLS = ["a_out", "e_out", "sin_phase", "cos_phase"]
# trajectory columns (data_generator.py); snapshot k is t = k (k = 1..20), snapshot 1 is not t=0
STATE_NAMES = ["x0", "x1", "x2", "y0", "y1", "y2", "vx0", "vx1", "vx2", "vy0", "vy1", "vy2"]


def _ic(df):
    X = np.column_stack([df.a_out, df.e_out, np.sin(df.phase_out), np.cos(df.phase_out)])
    return X, list(IC_COLS)


def _snap(traj, t):
    return traj[:, t - 1, :]


def fs1_ic(df, traj):
    X, names = _ic(df)
    return X, names, np.isfinite(X).all(1)


def fs2_ic_conserved(df, traj):
    X, names = _ic(df)
    X = np.column_stack([X, df.E0, df.Lz0])
    return X, names + ["E0", "Lz0"], np.isfinite(X).all(1)


def fs3_early_traj(df, traj, t_lo=1, t_hi=10):
    X = np.concatenate([_snap(traj, t) for t in range(t_lo, t_hi + 1)], axis=1)
    names = [f"{n}@t{t}" for t in range(t_lo, t_hi + 1) for n in STATE_NAMES]
    return X, names, np.isfinite(X).all(1)


def fs4_ic_late_state(df, traj, t=20):
    Xi, ic_names = _ic(df)
    X = np.column_stack([Xi, _snap(traj, t)])
    return X, ic_names + [f"{n}@t{t}" for n in STATE_NAMES], np.isfinite(X).all(1)


FEATURE_SETS = {
    "fs1_ic": fs1_ic,
    "fs2_ic_conserved": fs2_ic_conserved,
    "fs3_early_traj": fs3_early_traj,
    "fs4_ic_late_state": fs4_ic_late_state,
}
FS_LABEL = {"fs1_ic": "(1) Initial conditions", "fs2_ic_conserved": "(2) IC + E0, Lz0",
            "fs3_early_traj": "(3) Trajectory t=1–10", "fs4_ic_late_state": "(4) IC + state at t=20"}
IC_ONLY = {"fs1_ic", "fs2_ic_conserved"}
assert not (set(IC_COLS) & (LEAKY_COLS | META_ONLY))
