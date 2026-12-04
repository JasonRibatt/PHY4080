"""Score the trained models and write every result table and figure. Fast: no training.
  1. Accuracy / macro-F1 on val, the held-out grid blocks, and the 2,000-run off-grid test set
     (vs the single-run label and vs the K=5 majority label), plus trajectory-vs-IC on the same rows.
  2. Chaos ceiling (plug-in and leave-one-out) from the K=5 ensemble, accuracy by agreement level,
     and calibration of the softmax against the vote fractions.
  3. Mardling-Aarseth (MA) analytical baseline vs the models, as Survived-vs-not.

Usage: python evaluate.py [--no-plots]
Writes outputs/evaluation.json, outputs/RESULTS.md, outputs/<fs>/*_softmax_*.csv and outputs/figures/."""
import json
import os
import sys

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score

from data import (CLASSES, FEATURE_SETS, FS_LABEL, HELDOUT_BLOCKS, IC_ONLY, OUT, block_of, encode,
                  load_grid, load_test, make_splits)
from train import load_mlp, mlp_proba_np

MODELS = ["logreg", "mlp"]
OUTCOMES = CLASSES + ["Unresolved"]


# ================================================================ scoring helpers
def metrics(y, p):
    yhat = p.argmax(1)
    return {"n": int(len(y)),
            "accuracy": float(accuracy_score(y, yhat)),
            "macro_f1": float(f1_score(y, yhat, average="macro", labels=[0, 1, 2], zero_division=0)),
            "confusion": confusion_matrix(y, yhat, labels=[0, 1, 2]).tolist(),
            "per_class_f1": dict(zip(CLASSES, f1_score(y, yhat, average=None, labels=[0, 1, 2],
                                                       zero_division=0).round(4).tolist()))}


def loo_ceiling(V):
    """Accuracy of predicting one held-out vote from the majority of the other K-1 (ties split evenly)."""
    acc = np.zeros(len(V))
    for c in range(V.shape[1]):
        rest = V.copy(); rest[:, c] -= 1
        win = rest == rest.max(1, keepdims=True)
        acc += np.where(V[:, c] > 0, V[:, c] * win[:, c] / win.sum(1), 0)
    return acc / V.sum(1)


def predict(fs, grid, gtraj, std, ttraj, splits):
    """Softmax of both models for every row this feature set can score."""
    d = os.path.join(OUT, fs)
    sc = joblib.load(os.path.join(d, "scaler.joblib"))["scaler"]
    lr = joblib.load(os.path.join(d, "logreg.joblib"))
    mlp = load_mlp(os.path.join(d, "mlp.pt"))
    Xg, _, vg = FEATURE_SETS[fs](grid, gtraj)
    Xt, _, vt = FEATURE_SETS[fs](std, ttraj)
    rows = {k: splits[k][vg[splits[k]]] for k in ("val", "heldout_block", "grid_unresolved")}
    rows["test"] = np.where(vt)[0]
    P = {}
    for k, idx in rows.items():
        X = sc.transform((Xt if k == "test" else Xg)[idx])
        P[k] = {"logreg": lr.predict_proba(X), "mlp": mlp_proba_np(mlp, X)}
    return rows, P


def ensemble_and_ma(probs, idx, std, V, K):
    """Ceiling, agreement, calibration and MA analyses for one model's test softmax (rows idx of std)."""
    pred = probs.argmax(1)
    Vr = V[idx]; q = Vr / K
    s_lab, m_lab = std.label.values[idx], std.majority.values[idx]
    s_ok, m_ok = np.isin(s_lab, CLASSES), np.isin(m_lab, CLASSES)
    s_y = np.array([CLASSES.index(l) if l in CLASSES else -1 for l in s_lab])
    m_y = np.array([CLASSES.index(l) if l in CLASSES else -1 for l in m_lab])
    r = {"expected_acc_vs_votes": float(q[np.arange(len(q)), pred].mean()),
         "ceiling_plug_in_same_rows": float(q.max(1).mean()),
         "ceiling_loo_same_rows": float(loo_ceiling(Vr).mean())}

    agree = Vr.max(1).astype(int); by = {}
    for a in sorted(set(agree), reverse=True):
        mk = (agree == a) & m_ok
        by[f"{a}/{K}"] = {"n": int(mk.sum()),
                          "acc_vs_majority": float((pred[mk] == m_y[mk]).mean()) if mk.any() else None,
                          "acc_vs_standard": float((pred[mk & s_ok] == s_y[mk & s_ok]).mean()) if (mk & s_ok).any() else None,
                          "mean_pmax": float(probs[mk].max(1).mean()) if mk.any() else None}
    r["by_agreement"] = by

    # calibration vs vote fractions (the model puts 0 on Unresolved). If the softmax were the true outcome
    # probabilities, votes ~ Multinomial(K, p) and E[sum (p - q)^2] = sum p(1-p) / K: the noise floor.
    p4 = np.column_stack([probs, np.zeros(len(probs))])
    r["calibration"] = {"brier_vs_votes": float(((p4 - q) ** 2).sum(1).mean()),
                        "brier_noise_floor_if_calibrated": float(((probs * (1 - probs)).sum(1) / K).mean()),
                        "mean_total_variation": float(0.5 * np.abs(p4 - q).sum(1).mean())}
    conf = probs.max(1); hit = q[np.arange(len(q)), pred]
    bins = np.linspace(1 / 3, 1, 8); rel = []
    for lo, hi in zip(bins[:-1], bins[1:]):
        mk = (conf >= lo) & (conf < hi + (hi == 1))
        if mk.sum():
            rel.append({"bin": [round(lo, 3), round(hi, 3)], "n": int(mk.sum()),
                        "mean_conf": float(conf[mk].mean()), "mean_vote_share": float(hit[mk].mean())})
    r["reliability"] = rel
    r["ece_vs_votes"] = float(sum(b["n"] * abs(b["mean_conf"] - b["mean_vote_share"]) for b in rel) / len(conf))

    # MA baseline, Survived vs not, single-run labels
    surv = s_lab == "Survived"
    ratio, thresh = std.ma_ratio_init.values[idx], std.ma_thresh_init.values[idx]
    ma = ratio > thresh
    mdl = pred == CLASSES.index("Survived")
    slices = {"all resolved": s_ok,
              "metastable (Survived, MA fails)": s_ok & surv & ~ma,
              "MA passes but disrupted": s_ok & ~surv & ma,
              "near MA boundary (ratio/thresh in 0.8-1.25)": s_ok & (ratio / thresh >= 0.8) & (ratio / thresh <= 1.25)}
    r["survival_binary"] = {k: {"n": int(m.sum()),
                                "MA_acc": float((ma[m] == surv[m]).mean()) if m.any() else None,
                                "model_acc": float((mdl[m] == surv[m]).mean()) if m.any() else None}
                            for k, m in slices.items()}
    return r


def write_softmax(fs, m, rows, P, grid, std):
    d = os.path.join(OUT, fs)
    for k, idx in rows.items():
        if len(idx) == 0:
            continue
        src = std if k == "test" else grid
        t = pd.DataFrame(P[k][m], columns=[f"p_{c}" for c in CLASSES])
        t.insert(0, "run_id", src.run_id.values[idx])
        t.insert(1, "a_out", src.a_out.values[idx]); t.insert(2, "e_out", src.e_out.values[idx])
        t["pred"] = [CLASSES[i] for i in P[k][m].argmax(1)]
        t["label"] = src.label.values[idx]
        if k == "test":
            t["majority_label"] = src.majority.values[idx]
        t.to_csv(os.path.join(d, f"{m}_softmax_{k}.csv"), index=False)


# ================================================================ results markdown
def results_md(ev):
    c, M = ev["ceiling"], ev["models"]
    L = ["# Results", "",
         f"Off-grid test set: {c['n_test']} runs, each also re-run K={c['K']} times with 1e-10 phase nudges.", "",
         "## Accuracy", "",
         "| Model | Val macro-F1 | Held-out E/S | Held-out E/C | Test acc (single run) | Test macro-F1 | Test acc (majority) | n test |",
         "|---|---|---|---|---|---|---|---|"]
    for k, r in M.items():
        L.append(f"| {k} | {r['val']['macro_f1']:.3f} | {r['block_ES']['accuracy']:.3f} | {r['block_EC']['accuracy']:.3f} | "
                 f"{r['test_standard']['accuracy']:.3f} | {r['test_standard']['macro_f1']:.3f} | "
                 f"{r['test_majority']['accuracy']:.3f} | {r['test_standard']['n']} |")
    L += ["", "Trajectory sets (3, 4) only score runs still intact at their snapshots. Same-row comparison with the IC MLP:", ""]
    for fs, s in ev["same_rows"].items():
        L.append(f"- {FS_LABEL[fs]}: n={s['n']}, IC MLP {s['ic_mlp_acc']:.3f} vs {s['traj_mlp_acc']:.3f} "
                 f"({100 * (s['traj_mlp_acc'] - s['ic_mlp_acc']):+.1f} pts)")
    L += ["", "## Chaos ceiling and calibration", "",
          f"Ceiling: plug-in {c['plug_in_mean_agreement']:.3f}, leave-one-out {c['leave_one_out']:.3f}; "
          f"unanimous {c['share_unanimous']:.1%}; agreement counts {c['agreement_distribution']}", "",
          "| Model | expected acc on a realization | ceiling (plug-in / LOO, same rows) | Brier vs votes (floor) | ECE |",
          "|---|---|---|---|---|"]
    for k, r in M.items():
        e = r["ensemble"]; cal = e["calibration"]
        L.append(f"| {k}{'' if k.split('/')[0] in IC_ONLY else ' *'} | {e['expected_acc_vs_votes']:.3f} | "
                 f"{e['ceiling_plug_in_same_rows']:.3f} / {e['ceiling_loo_same_rows']:.3f} | "
                 f"{cal['brier_vs_votes']:.3f} ({cal['brier_noise_floor_if_calibrated']:.3f}) | {e['ece_vs_votes']:.3f} |")
    L += ["", "\\* trajectory sets: ensemble columns are for reference only (the perturbed siblings' trajectories are not saved).",
          "", "## Mardling–Aarseth baseline (Survived vs not, single-run labels)", ""]
    keys = list(next(iter(M.values()))["ensemble"]["survival_binary"])
    L += ["| Model | " + " | ".join(keys) + " |", "|" + "---|" * (len(keys) + 1)]
    for k, r in M.items():
        L.append(f"| {k} | " + " | ".join(f"MA {v['MA_acc']:.3f} vs model {v['model_acc']:.3f} (n={v['n']})" if v["n"] else "n=0"
                                         for v in r["ensemble"]["survival_binary"].values()) + " |")
    return "\n".join(L) + "\n"


# ================================================================ figures
def make_figures(ev, grid):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap
    from matplotlib.patches import Rectangle

    SURF, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
    BLUE, ORANGE, AQUA, GREY = "#2a78d6", "#eb6834", "#1baf7a", "#b9b8b2"
    CLS_COL = {"Ejection": BLUE, "Survived": ORANGE, "Collision": AQUA, "Unresolved": GREY}
    SEQ = LinearSegmentedColormap.from_list("blue", ["#f4f8fd", "#a9c9f0", "#2a78d6", "#0d3b73"])
    plt.rcParams.update({"figure.facecolor": SURF, "axes.facecolor": SURF, "axes.edgecolor": GRID, "axes.labelcolor": INK2,
                         "xtick.color": INK2, "ytick.color": INK2, "text.color": INK, "font.size": 10,
                         "axes.spines.top": False, "axes.spines.right": False})
    FIG = os.path.join(OUT, "figures"); os.makedirs(FIG, exist_ok=True)
    M, C = ev["models"], ev["ceiling"]

    def save(fig, name):
        fig.savefig(os.path.join(FIG, name), dpi=160); plt.close(fig)

    # 1. outcome map with held-out blocks and the MA boundary
    fig, ax = plt.subplots(figsize=(7.6, 5.2))
    da, de = 0.1125, 0.95 / 24
    rng = np.random.default_rng(0)
    for lab in ["Unresolved", "Ejection", "Survived", "Collision"]:
        s = grid[grid.label == lab]
        ax.scatter(s.a_out + (s.phase_out / (2 * np.pi) - 0.5) * da * 0.8, s.e_out + (rng.random(len(s)) - 0.5) * de * 0.8,
                   s=3 if lab != "Unresolved" else 14, c=CLS_COL[lab], lw=0, label=f"{lab} ({len(s):,})")
    A, E = np.meshgrid(np.linspace(0.9, 3.6, 400), np.linspace(0, 0.95, 400))
    thr = 2.8 * 1.5 ** 0.4 * (1 + E) ** 0.4 / (1 - E) ** 1.2
    ax.contour(A, E, A / 0.5 - thr, levels=[0], colors=INK, linewidths=1.2)
    ax.text(3.3, 0.27, "Mardling–Aarseth\nboundary", fontsize=8, ha="center", bbox=dict(fc=SURF, ec="none", alpha=0.85, pad=1.5))
    for bn, b in HELDOUT_BLOCKS.items():
        (a0, a1), (e0, e1) = b["a_out"], b["e_out"]
        ax.add_patch(Rectangle((a0 - da / 2, e0 - de / 2), a1 - a0 + da, e1 - e0 + de, fill=False, ec=INK, lw=1.5, ls="--"))
        ax.text(a1 + da / 2 + 0.03, e1 + de / 2, "held-out\n" + {"block_ES": "E/S", "block_EC": "E/C"}[bn], va="top", fontsize=8.5)
    ax.set_xlabel("a_out"); ax.set_ylabel("e_out"); ax.set_xlim(0.85, 3.65); ax.set_ylim(-0.02, 0.97)
    ax.set_title("Outcomes by initial condition (25 phases per cell, jittered)", loc="left", fontsize=11)
    ax.legend(loc="upper left", bbox_to_anchor=(1.0, 1.0), frameon=False, markerscale=4, fontsize=9)
    fig.tight_layout(); save(fig, "outcome_map.png")

    # 2. test accuracy against the chaos ceiling
    rows = [("fs1_ic", "logreg"), ("fs1_ic", "mlp"), ("fs2_ic_conserved", "logreg"), ("fs2_ic_conserved", "mlp"),
            ("fs3_early_traj", "mlp"), ("fs4_ic_late_state", "mlp")]
    lab = [f"{FS_LABEL[f]} · {'MLP' if m == 'mlp' else 'LogReg'}" for f, m in rows]
    s_acc = [M[f"{f}/{m}"]["test_standard"]["accuracy"] for f, m in rows]
    m_acc = [M[f"{f}/{m}"]["test_majority"]["accuracy"] for f, m in rows]
    fig, ax = plt.subplots(figsize=(9.2, 4.4)); y = np.arange(len(rows))
    ax.axvspan(C["leave_one_out"], C["plug_in_mean_agreement"], color=GREY, alpha=0.35, lw=0)
    ax.text((C["leave_one_out"] + C["plug_in_mean_agreement"]) / 2, -0.95,
            f"chaos ceiling\n{C['leave_one_out']:.3f}–{C['plug_in_mean_agreement']:.3f}", ha="center", va="bottom", fontsize=8, color=INK2)
    base = C["majority_class_rate"]
    ax.axvline(base, color=INK2, lw=1, ls=":"); ax.text(base + 0.004, -0.95, f"majority class\n{base:.3f}", fontsize=8, color=INK2, va="bottom")
    ax.barh(y - 0.19, s_acc, 0.36, color=BLUE, label="vs single-run label")
    ax.barh(y + 0.19, m_acc, 0.36, color=ORANGE, label=f"vs majority-vote label (K={C['K']})")
    for yy, a, b in zip(y, s_acc, m_acc):
        ax.text(a + 0.004, yy - 0.19, f"{a:.3f}", va="center", fontsize=8, color=INK2)
        ax.text(b + 0.004, yy + 0.19, f"{b:.3f}", va="center", fontsize=8, color=INK2)
    ax.set_yticks(y, lab, fontsize=9); ax.set_ylim(len(rows) - 0.4, -1.1); ax.set_xlim(0.4, 0.96)
    ax.set_xlabel(f"test accuracy ({C['n_test']:,} off-grid runs)"); ax.grid(axis="x", color=GRID, lw=0.6); ax.set_axisbelow(True)
    ax.set_title("Test accuracy against the chaos ceiling", loc="left", fontsize=11, pad=30)
    h, l = ax.get_legend_handles_labels()
    fig.tight_layout(rect=(0, 0.13, 1, 1))
    fig.legend(h, l, loc="lower left", ncol=2, frameon=False, fontsize=9, bbox_to_anchor=(0.01, 0.045))
    fig.text(0.015, 0.012, "Trajectory models (3, 4) score fewer rows: runs that collide before their snapshots are excluded.",
             fontsize=7.5, color=INK2, ha="left")
    save(fig, "accuracy_vs_ceiling.png")

    # 3. accuracy by ensemble agreement
    ms = [("fs1_ic/mlp", "(1) IC · MLP", BLUE), ("fs2_ic_conserved/mlp", "(2) IC+E0,Lz0 · MLP", ORANGE),
          ("fs4_ic_late_state/mlp", "(4) IC+t=20 · MLP*", AQUA)]
    K = C["K"]; levels = [f"{a}/{K}" for a in (K, K - 1, K - 2)]
    fig, ax = plt.subplots(figsize=(7.2, 4.0)); x = np.arange(len(levels)); w = 0.26
    for i, (k, name, col) in enumerate(ms):
        v = [M[k]["ensemble"]["by_agreement"].get(l, {}).get("acc_vs_majority") or 0 for l in levels]
        ax.bar(x + (i - 1) * w, v, w * 0.92, color=col, label=name)
        for xx, vv in zip(x + (i - 1) * w, v):
            ax.text(xx, vv + 0.012, f"{vv:.2f}", ha="center", fontsize=8, color=INK2)
    ns = [M["fs1_ic/mlp"]["ensemble"]["by_agreement"].get(l, {}).get("n", 0) for l in levels]
    ax.set_xticks(x, [f"{l} agree\n(n={n})" for l, n in zip(levels, ns)]); ax.set_ylim(0, 1.05)
    ax.set_ylabel("accuracy vs majority label"); ax.grid(axis="y", color=GRID, lw=0.6); ax.set_axisbelow(True)
    ax.legend(frameon=False, fontsize=8.5, loc="upper right")
    ax.set_title("Accuracy by ensemble agreement (* trajectory model: fewer rows)", loc="left", fontsize=10.5)
    fig.tight_layout(); save(fig, "accuracy_by_agreement.png")

    # 4. reliability vs vote fractions
    fig, axes = plt.subplots(1, 2, figsize=(8.6, 4.0), sharey=True)
    for ax, (k, name) in zip(axes, [("fs1_ic/mlp", "(1) Initial conditions · MLP"), ("fs4_ic_late_state/mlp", "(4) IC + t=20 · MLP")]):
        e = M[k]["ensemble"]; rel = e["reliability"]
        conf = [b["mean_conf"] for b in rel]; share = [b["mean_vote_share"] for b in rel]
        ax.plot([1 / 3, 1], [1 / 3, 1], color=GREY, lw=1, ls="--")
        ax.plot(conf, share, "-o", color=BLUE, ms=6, lw=1.6, mec=SURF, mew=1.5)
        for c_, s_, b in zip(conf, share, rel):
            ax.text(c_ + 0.012, s_ - 0.035, f"n={b['n']}", fontsize=7, color=INK2)
        cal = e["calibration"]
        ax.text(0.36, 0.95, f"ECE vs votes {e['ece_vs_votes']:.3f}\nBrier {cal['brier_vs_votes']:.3f} "
                            f"(floor {cal['brier_noise_floor_if_calibrated']:.3f})", fontsize=8, color=INK2, va="top")
        ax.set_xlim(0.32, 1.02); ax.set_ylim(0.32, 1.02); ax.set_title(name, loc="left", fontsize=10)
        ax.set_xlabel("model confidence (max softmax)"); ax.grid(color=GRID, lw=0.5); ax.set_axisbelow(True)
    axes[0].set_ylabel(f"share of K={K} votes for the predicted class")
    fig.suptitle("Calibration against the ensemble votes", x=0.01, ha="left", fontsize=11)
    fig.tight_layout(); save(fig, "calibration_vs_votes.png")

    # 5. MA baseline vs models
    sl = ["all resolved", "near MA boundary (ratio/thresh in 0.8-1.25)", "metastable (Survived, MA fails)"]
    nice = ["All test runs", "Near the MA boundary\n(ratio/threshold 0.8–1.25)", "Metastable survivors\n(Survived, MA fails)"]
    ms = [("fs1_ic/logreg", "(1) IC · LogReg", ORANGE), ("fs1_ic/mlp", "(1) IC · MLP", BLUE), ("fs4_ic_late_state/mlp", "(4) IC+t=20 · MLP", AQUA)]
    SB = {k: M[k]["ensemble"]["survival_binary"] for k, _, _ in ms}
    fig, ax = plt.subplots(figsize=(8.2, 4.0)); x = np.arange(len(sl)); w = 0.2
    ma = [SB["fs1_ic/mlp"][s]["MA_acc"] for s in sl]
    ax.bar(x - 1.5 * w, ma, w * 0.92, color=GREY, label="Mardling–Aarseth at t=0")
    for i, (k, name, col) in enumerate(ms):
        ax.bar(x + (i - 0.5) * w, [SB[k][s]["model_acc"] for s in sl], w * 0.92, color=col, label=name)
    for i, s in enumerate(sl):
        for j, v in enumerate([ma[i]] + [SB[k][s]["model_acc"] for k, _, _ in ms]):
            if not (j == 0 and v == 0):
                ax.text(x[i] + (j - 1.5) * w, v + 0.015, f"{v:.2f}", ha="center", fontsize=7.5, color=INK2)
    ax.set_xticks(x, [f"{a}\nn={SB['fs1_ic/mlp'][s]['n']}" for a, s in zip(nice, sl)], fontsize=8.5)
    ax.set_ylim(0, 1.1); ax.set_ylabel("accuracy: Survived vs not")
    ax.grid(axis="y", color=GRID, lw=0.6); ax.set_axisbelow(True)
    ax.text(x[2] - 1.5 * w, 0.06, "0 by\ndefinition", ha="center", fontsize=7, color=INK2)
    fig.suptitle("Predicting survival: models vs the Mardling–Aarseth criterion", x=0.01, ha="left", fontsize=10.5)
    h, l = ax.get_legend_handles_labels()
    fig.tight_layout(rect=(0, 0, 1, 0.87))
    fig.legend(h, l, loc="upper left", ncol=4, frameon=False, fontsize=8, bbox_to_anchor=(0.01, 0.93))
    save(fig, "ma_baseline.png")

    # 6. confusion matrices on the test set
    fig, axes = plt.subplots(2, 4, figsize=(12.4, 6.0)); short = ["Eject", "Surv", "Collide"]
    for j, fs in enumerate(FEATURE_SETS):
        for i, m in enumerate(MODELS):
            ax = axes[i, j]; r = M[f"{fs}/{m}"]["test_standard"]
            cm = np.array(r["confusion"], float); rown = cm / np.maximum(cm.sum(1, keepdims=True), 1)
            ax.imshow(rown, cmap=SEQ, vmin=0, vmax=1)
            for a in range(3):
                for b in range(3):
                    ax.text(b, a, f"{int(cm[a, b])}", ha="center", va="center", fontsize=9, color="white" if rown[a, b] > 0.55 else INK)
            ax.set_xticks(range(3), short, fontsize=8); ax.set_yticks(range(3), short, fontsize=8)
            for s in ax.spines.values():
                s.set_visible(False)
            ax.set_title(f"{FS_LABEL[fs]}\n{'LogReg' if m == 'logreg' else 'MLP'}  acc {r['accuracy']:.3f} · F1 {r['macro_f1']:.3f}",
                         fontsize=8.5, loc="left")
    fig.suptitle("Confusion matrices — off-grid test set (rows = true; shading = recall)", x=0.01, ha="left", fontsize=11)
    fig.tight_layout(); save(fig, "confusion_test.png")


# ================================================================ main
if __name__ == "__main__":
    grid, gtraj = load_grid()
    std, ens, ttraj = load_test()
    std["majority"] = ens.label.values
    splits = make_splits(grid)
    V = ens[[f"votes_{c}" for c in OUTCOMES]].to_numpy(float)
    K = int(V.sum(1)[0]); assert (V.sum(1) == K).all()
    resolved = std.label.isin(CLASSES).values

    ev = {"ceiling": {"n_test": int(len(std)), "K": K,
                      "plug_in_mean_agreement": float((V.max(1) / K).mean()),   # optimistic
                      "leave_one_out": float(loo_ceiling(V).mean()),             # pessimistic
                      "share_unanimous": float((V.max(1) == K).mean()),
                      "agreement_distribution": {f"{a}/{K}": int((V.max(1) == a).sum()) for a in range(1, K + 1)},
                      "majority_class_rate": float(std.label[resolved].value_counts().max() / resolved.sum())},
          "models": {}, "same_rows": {}}
    test_pred = {}
    for fs in FEATURE_SETS:
        if not os.path.exists(os.path.join(OUT, fs, "mlp.pt")):
            print(f"skip {fs}: not trained"); continue
        rows, P = predict(fs, grid, gtraj, std, ttraj, splits)
        for m in MODELS:
            r = {}
            for k in ("val", "heldout_block"):
                r[k] = metrics(encode(grid.label.values[rows[k]]), P[k][m])
            for bn, msk in block_of(grid, rows["heldout_block"]).items():
                r[bn] = metrics(encode(grid.label.values[rows["heldout_block"]][msk]), P["heldout_block"][m][msk])
            ti = rows["test"]
            s_ok = np.isin(std.label.values[ti], CLASSES); m_ok = np.isin(std.majority.values[ti], CLASSES)
            r["test_standard"] = metrics(encode(std.label.values[ti][s_ok]), P["test"][m][s_ok])
            r["test_majority"] = metrics(encode(std.majority.values[ti][m_ok]), P["test"][m][m_ok])
            r["ensemble"] = ensemble_and_ma(P["test"][m], ti, std, V, K)
            ev["models"][f"{fs}/{m}"] = r
            write_softmax(fs, m, rows, P, grid, std)
        test_pred[fs] = pd.Series(P["test"]["mlp"].argmax(1), index=rows["test"])
        print(f"{fs:18s} test acc  logreg {ev['models'][fs + '/logreg']['test_standard']['accuracy']:.3f}"
              f"  mlp {ev['models'][fs + '/mlp']['test_standard']['accuracy']:.3f}", flush=True)

    # trajectory MLPs vs the IC MLP on exactly the rows the trajectory set can score
    for fs in ("fs3_early_traj", "fs4_ic_late_state"):
        if fs in test_pred and "fs1_ic" in test_pred:
            idx = test_pred[fs].index[resolved[test_pred[fs].index]]
            y = encode(std.label.values[idx])
            ev["same_rows"][fs] = {"n": int(len(idx)),
                                   "ic_mlp_acc": float((test_pred["fs1_ic"].loc[idx].values == y).mean()),
                                   "traj_mlp_acc": float((test_pred[fs].loc[idx].values == y).mean())}

    with open(os.path.join(OUT, "evaluation.json"), "w") as f:
        json.dump(ev, f, indent=1)
    md = results_md(ev)
    open(os.path.join(OUT, "RESULTS.md"), "w").write(md)
    print(md)
    if "--no-plots" not in sys.argv:
        make_figures(ev, grid)
        print("figures ->", os.path.join(OUT, "figures"))
