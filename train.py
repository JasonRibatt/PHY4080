"""Train multinomial logistic regression + a tuned MLP on each feature set, using only the grid.
Selection is by validation macro-F1. The off-grid test set is never read here: evaluate.py scores it
after every model is fixed.

Usage: python train.py [feature_set ...]        (default: all four)
Writes outputs/<feature_set>/{scaler.joblib, logreg.joblib, mlp.pt, train_report.json} and outputs/split_indices.*"""
import itertools
import json
import os
import sys
import time

import joblib
import numpy as np
import torch
import torch.nn as nn
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.preprocessing import StandardScaler

from data import FEATURE_SETS, OUT, SEED, encode, load_grid, make_splits, save_splits

torch.set_num_threads(max(1, os.cpu_count() or 1))

MLP_GRID = {"hidden": [(64, 64), (128, 128), (256, 128, 64)], "dropout": [0.1, 0.3], "wd": [1e-4, 1e-2]}
LR_GRID = {"C": [0.01, 0.1, 1, 10, 100], "class_weight": [None, "balanced"]}
EPOCHS, PATIENCE = 400, 40
if os.environ.get("QUICK"):   # smoke test only: QUICK=1 python train.py
    MLP_GRID = {"hidden": [(32,)], "dropout": [0.1], "wd": [1e-4]}
    EPOCHS = 5


class MLP(nn.Module):
    def __init__(self, d_in, hidden, dropout, n_out=3):
        super().__init__()
        layers, d = [], d_in
        for h in hidden:
            layers += [nn.Linear(d, h), nn.ReLU(), nn.Dropout(dropout)]
            d = h
        layers.append(nn.Linear(d, n_out))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


def train_mlp(Xtr, ytr, Xva, yva, hidden, dropout, wd, lr=1e-3, bs=256, seed=SEED):
    """AdamW + ReduceLROnPlateau, early stopping on val macro-F1. Returns (model, best val F1, best epoch)."""
    torch.manual_seed(seed); np.random.seed(seed)
    m = MLP(Xtr.shape[1], hidden, dropout)
    opt = torch.optim.AdamW(m.parameters(), lr=lr, weight_decay=wd)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=15)
    lossf = nn.CrossEntropyLoss()
    Xt, yt = torch.tensor(Xtr, dtype=torch.float32), torch.tensor(ytr)
    Xv, yv = torch.tensor(Xva, dtype=torch.float32), torch.tensor(yva)
    best, best_state, bad, best_ep = -1, None, 0, 0
    g = torch.Generator().manual_seed(seed)
    for ep in range(EPOCHS):
        m.train()
        perm = torch.randperm(len(Xt), generator=g)
        for i in range(0, len(Xt), bs):
            b = perm[i:i + bs]
            opt.zero_grad(); lossf(m(Xt[b]), yt[b]).backward(); opt.step()
        m.eval()
        with torch.no_grad():
            lv = m(Xv); vloss = lossf(lv, yv).item()
            vf1 = f1_score(yva, lv.argmax(1).numpy(), average="macro")
        sched.step(vloss)
        if vf1 > best + 1e-4:
            best, best_state, bad, best_ep = vf1, {k: v.clone() for k, v in m.state_dict().items()}, 0, ep
        else:
            bad += 1
            if bad >= PATIENCE:
                break
    m.load_state_dict(best_state); m.eval()
    return m, best, best_ep


def mlp_proba_np(m, X):
    with torch.no_grad():
        return torch.softmax(m(torch.tensor(X, dtype=torch.float32)), 1).numpy()


def load_mlp(path):
    ck = torch.load(path)
    m = MLP(ck["d_in"], ck["hidden"], ck["dropout"])
    m.load_state_dict(ck["state_dict"]); m.eval()
    return m


def train_feature_set(name, grid, gtraj, splits):
    d = os.path.join(OUT, name); os.makedirs(d, exist_ok=True)
    Xg, cols, valid = FEATURE_SETS[name](grid, gtraj)
    sp = {k: splits[k][valid[splits[k]]] for k in ("train", "val")}       # drop non-finite (collided) rows

    scaler = StandardScaler().fit(Xg[sp["train"]])                         # train rows only
    joblib.dump({"scaler": scaler, "feature_names": cols}, os.path.join(d, "scaler.joblib"))
    X = {k: scaler.transform(Xg[v]) for k, v in sp.items()}
    y = {k: encode(grid.label.values[v]) for k, v in sp.items()}
    report = {"feature_set": name, "n_features": len(cols),
              "features": cols if len(cols) <= 16 else cols[:16] + ["..."],
              "sizes": {k: int(len(v)) for k, v in sp.items()},
              "grid_rows_dropped_nonfinite": grid.label[~valid].value_counts().to_dict(), "models": {}}

    # ---- logistic regression ----
    best = None
    for C, cw in itertools.product(LR_GRID["C"], LR_GRID["class_weight"]):
        lr = LogisticRegression(C=C, class_weight=cw, max_iter=5000, random_state=SEED).fit(X["train"], y["train"])
        f = f1_score(y["val"], lr.predict(X["val"]), average="macro")
        if best is None or f > best[0]:
            best = (f, lr, {"C": C, "class_weight": cw})
    joblib.dump(best[1], os.path.join(d, "logreg.joblib"))
    report["models"]["logreg"] = {"hyperparams": best[2], "val_macro_f1": round(float(best[0]), 4)}

    # ---- MLP ----
    best, trials = None, []
    for hidden, dr, wd in itertools.product(MLP_GRID["hidden"], MLP_GRID["dropout"], MLP_GRID["wd"]):
        t0 = time.time()
        m, vf1, ep = train_mlp(X["train"], y["train"], X["val"], y["val"], hidden, dr, wd)
        trials.append({"hidden": list(hidden), "dropout": dr, "weight_decay": wd, "val_macro_f1": round(vf1, 4),
                       "best_epoch": ep, "sec": round(time.time() - t0, 1)})
        if best is None or vf1 > best[0]:
            best = (vf1, m, {"hidden": list(hidden), "dropout": dr, "weight_decay": wd, "lr": 1e-3, "best_epoch": ep})
    torch.save({"state_dict": best[1].state_dict(), "d_in": X["train"].shape[1], **best[2]}, os.path.join(d, "mlp.pt"))
    report["models"]["mlp"] = {"hyperparams": best[2], "val_macro_f1": round(float(best[0]), 4), "tuning_trials": trials}

    with open(os.path.join(d, "train_report.json"), "w") as f:
        json.dump(report, f, indent=1)
    return report


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    grid, gtraj = load_grid()
    splits = make_splits(grid)
    save_splits(splits, os.path.join(OUT, "split_indices.npz"))
    for name in (sys.argv[1:] or list(FEATURE_SETS)):
        t0 = time.time()
        r = train_feature_set(name, grid, gtraj, splits)
        for mn, mr in r["models"].items():
            print(f"{name:18s} {mn:6s} val macro-F1 {mr['val_macro_f1']:.3f} | {mr['hyperparams']}")
        print(f"  ({time.time() - t0:.0f}s) sizes={r['sizes']}", flush=True)
