"""Train, tune, evaluate and log all experiments (CRISP-DM: Modelling + Evaluation).
Run: python -m src.train      (about 2-4 minutes on a laptop)

Protocol
  * Official UCI split: tune with 5-fold stratified CV on adult.data only; touch adult.test once, at the end.
  * Hyperparameters chosen by CV ROC-AUC (threshold-free, robust to the 76/24 imbalance).
  * Every run is appended to results/experiments.jsonl (see tracking.py).
"""
import json
import time

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score, precision_score, recall_score,
                             roc_auc_score, roc_curve)
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline

from . import tracking
from .data import ROOT, data_version, load_raw, split_xy
from .features import build_preprocessor

SEED = 42
FIG, RES, MOD = ROOT / "figures", ROOT / "results", ROOT / "models"
CV = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
BLUE, ORANGE, GREEN, GREY = "#0B4DC7", "#F68B28", "#00B386", "#8A97A6"
plt.rcParams.update({"font.family": "Arial", "font.size": 10, "axes.spines.top": False, "axes.spines.right": False})


def evaluate(model, X, y):
    p = model.predict_proba(X)[:, 1]
    yhat = (p >= 0.5).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, yhat).ravel()
    return {
        "accuracy": accuracy_score(y, yhat), "precision": precision_score(y, yhat, zero_division=0),
        "recall": recall_score(y, yhat), "f1": f1_score(y, yhat), "roc_auc": roc_auc_score(y, p),
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
    }, p


def group_rates(y, p, groups):
    """Selection rate and true-positive rate per group (demographic parity / equal opportunity)."""
    out = {}
    yhat = (p >= 0.5).astype(int)
    for g in sorted(pd.unique(groups)):
        m = groups == g
        out[g] = {"n": int(m.sum()), "selection_rate": round(float(yhat[m].mean()), 3),
                  "tpr": round(float(yhat[m & (y == 1)].mean()), 3)}
    return out


def main():
    for d in (FIG, RES, MOD):
        d.mkdir(exist_ok=True)
    tracking.reset()
    train, test = load_raw()
    n_dup = int(train.duplicated().sum())
    train = train.drop_duplicates().reset_index(drop=True)  # row-level cleaning: not part of the pipeline
    Xtr, ytr = split_xy(train)
    Xte, yte = split_xy(test)
    dv = data_version()
    print(f"data {dv}  train {Xtr.shape} (dropped {n_dup} duplicates)  test {Xte.shape}")

    runs = [
        dict(id="EXP-01", name="Majority-class dummy", variant="engineered",
             est=DummyClassifier(strategy="most_frequent"), grid={},
             obs="Floor: 76% accuracy with zero recall, so accuracy alone is misleading here.",
             nxt="Use F1, recall and ROC-AUC as the main metrics."),
        dict(id="EXP-02", name="Logistic Regression (basic features)", variant="basic",
             est=LogisticRegression(max_iter=3000), grid={"clf__C": [1.0]},
             obs="Minimal preprocessing only: impute, one-hot all 8 categoricals, scale raw numerics.",
             nxt="Apply the engineered pipeline (log transforms, flags, rare-level grouping) and tune C."),
        dict(id="EXP-03", name="Logistic Regression (engineered)", variant="engineered",
             est=LogisticRegression(max_iter=3000), grid={"clf__C": [0.01, 0.1, 1.0, 10.0]},
             obs="Baseline model. Compare with EXP-02 to isolate the effect of feature engineering.",
             nxt="Try a tree ensemble to capture interactions (e.g., married x education) that a linear model misses."),
        dict(id="EXP-04", name="Random Forest", variant="engineered",
             est=RandomForestClassifier(n_estimators=300, max_features="sqrt", n_jobs=1, random_state=SEED),
             grid={"clf__max_depth": [None, 20], "clf__min_samples_leaf": [1, 5]},
             obs="Bagged trees; deeper trees with min_samples_leaf>1 control overfitting.",
             nxt="Boosting usually beats bagging on tabular data; try gradient boosting."),
        dict(id="EXP-05", name="Hist. Gradient Boosting", variant="engineered",
             est=HistGradientBoostingClassifier(max_iter=500, early_stopping=True, validation_fraction=0.1,
                                                n_iter_no_change=20, random_state=SEED),
             grid={"clf__learning_rate": [0.05, 0.1], "clf__max_leaf_nodes": [15, 31], "clf__l2_regularization": [0.0, 1.0]},
             obs="Advanced model: histogram-based gradient-boosted trees (LightGBM-style) with early stopping.",
             nxt="Recall on >50K is the weak spot; test class weighting."),
        dict(id="EXP-06", name="Hist. Gradient Boosting (balanced)", variant="engineered", from_best="EXP-05",
             est=None, grid={},
             obs="Same as EXP-05 but class_weight='balanced': trades precision for recall.",
             nxt="Choose the operating point from the business cost of FN vs FP; check group fairness."),
        dict(id="EXP-07", name="Hist. Gradient Boosting (no sex/race)", variant="engineered", from_best="EXP-05",
             est=None, grid={}, drop=["sex", "race"],
             obs="Fairness ablation: remove the protected attributes sex and race from the inputs.",
             nxt="Proxies (relationship = Husband/Wife) still carry sex; a real system needs a fairness metric, not just removal."),
    ]

    results, probs, best = [], {}, {}
    for r in runs:
        Xa, Xb = Xtr, Xte
        if r.get("drop"):
            Xa, Xb = Xtr.drop(columns=r["drop"]), Xte.drop(columns=r["drop"])
        if r.get("from_best"):
            base = best[r["from_best"]]
            est = HistGradientBoostingClassifier(**base.named_steps["clf"].get_params())
            if r["id"] == "EXP-06":
                est.set_params(class_weight="balanced")
            pipe = Pipeline([("prep", build_preprocessor(r["variant"], drop=r.get("drop"))), ("clf", est)])
            grid = {}
        else:
            pipe = Pipeline([("prep", build_preprocessor(r["variant"])), ("clf", r["est"])])
            grid = r["grid"]

        t0 = time.time()
        gs = GridSearchCV(pipe, grid or [{}], scoring="roc_auc", cv=CV, n_jobs=-1, refit=True)
        gs.fit(Xa, ytr)
        fit_s = time.time() - t0
        model = gs.best_estimator_
        best[r["id"]] = model
        m, p = evaluate(model, Xb, yte)
        probs[r["id"]] = p
        cv_auc = float(gs.best_score_)
        cv_std = float(gs.cv_results_["std_test_score"][gs.best_index_])
        n_feat = len(model.named_steps["prep"].named_steps["ct"].get_feature_names_out())
        clf_params = {k: v for k, v in model.named_steps["clf"].get_params().items()
                      if k in ("C", "max_iter", "n_estimators", "max_depth", "min_samples_leaf", "max_features",
                               "learning_rate", "max_leaf_nodes", "l2_regularization", "class_weight", "strategy",
                               "early_stopping")}
        if isinstance(model.named_steps["clf"], HistGradientBoostingClassifier):
            clf_params["boosting_rounds_used"] = int(model.named_steps["clf"].n_iter_)
        metrics = {k: (round(v, 4) if isinstance(v, float) else v) for k, v in m.items()}
        metrics.update(cv_roc_auc=round(cv_auc, 4), cv_roc_auc_std=round(cv_std, 4), fit_seconds=round(fit_s, 1))
        config = {"algorithm": type(model.named_steps["clf"]).__name__, "features": r["variant"],
                  "n_features_after_encoding": n_feat, "dropped_inputs": r.get("drop", []),
                  "search_grid": {k: list(v) for k, v in grid.items()}, "selected": clf_params,
                  "cv": "5-fold stratified, seed 42", "threshold": 0.5}
        tracking.log_run(r["id"], r["name"], config, dv, metrics, r["obs"], r["nxt"])
        results.append({"id": r["id"], "model": r["name"], **metrics, "n_features": n_feat,
                        "params": json.dumps(clf_params)})
        print(f"{r['id']} {r['name']:<42} cvAUC {cv_auc:.4f}  test AUC {m['roc_auc']:.4f}  F1 {m['f1']:.4f}  "
              f"rec {m['recall']:.3f}  ({fit_s:.0f}s)  {clf_params}")

    df = pd.DataFrame(results)
    df.to_csv(RES / "metrics.csv", index=False)

    # ---- figures for the three required models ----
    main3 = [("EXP-03", "Logistic Regression", BLUE), ("EXP-04", "Random Forest", GREEN),
             ("EXP-05", "Gradient Boosting", ORANGE)]
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.2))
    for ax, (eid, label, _) in zip(axes, main3):
        row = df.set_index("id").loc[eid]
        cm = np.array([[row.tn, row.fp], [row.fn, row.tp]])
        ax.imshow(cm, cmap="Blues")
        for i in range(2):
            for j in range(2):
                ax.text(j, i, f"{cm[i, j]:,}\n({cm[i, j] / cm.sum():.1%})", ha="center", va="center",
                        color="white" if cm[i, j] > cm.max() / 2 else "black", fontsize=9)
        ax.set_xticks([0, 1], ["<=50K", ">50K"]); ax.set_yticks([0, 1], ["<=50K", ">50K"])
        ax.set_xlabel("Predicted"); ax.set_ylabel("Actual"); ax.set_title(f"{label} ({eid})")
    fig.tight_layout(); fig.savefig(FIG / "model_confusion_matrices.png", dpi=200); plt.close(fig)

    fig, ax = plt.subplots(figsize=(4.6, 4))
    for eid, label, col in main3:
        fpr, tpr, _ = roc_curve(yte, probs[eid])
        ax.plot(fpr, tpr, color=col, label=f"{label} (AUC {roc_auc_score(yte, probs[eid]):.3f})")
    ax.plot([0, 1], [0, 1], ls="--", color=GREY, lw=1)
    ax.set_xlabel("False positive rate"); ax.set_ylabel("True positive rate"); ax.set_title("ROC curves (test set)")
    ax.legend(frameon=False, loc="lower right", fontsize=9)
    fig.tight_layout(); fig.savefig(FIG / "model_roc_curves.png", dpi=200); plt.close(fig)

    # ---- permutation importance of raw inputs for the best model ----
    hgb = best["EXP-05"]
    pi = permutation_importance(hgb, Xte, yte, scoring="roc_auc", n_repeats=5, random_state=SEED, n_jobs=-1)
    imp = pd.Series(pi.importances_mean, index=Xte.columns).sort_values()
    imp.index = [f"{c} (dropped)" if c in ("fnlwgt", "education") else c for c in imp.index]
    imp.round(4).to_csv(RES / "permutation_importance.csv", header=["auc_drop"])
    fig, ax = plt.subplots(figsize=(5, 4))
    ax.barh(imp.index, imp.values, color=[ORANGE if v == imp.max() else BLUE for v in imp.values])
    ax.set_xlabel("Drop in test ROC-AUC when shuffled"); ax.set_title("What the gradient-boosting model relies on")
    fig.tight_layout(); fig.savefig(FIG / "model_permutation_importance.png", dpi=200); plt.close(fig)

    # ---- fairness check: by sex, with and without protected attributes ----
    fair = {"EXP-05": group_rates(yte, probs["EXP-05"], Xte["sex"].to_numpy()),
            "EXP-07": group_rates(yte, probs["EXP-07"], Xte["sex"].to_numpy())}
    (RES / "fairness_by_sex.json").write_text(json.dumps(fair, indent=2))
    print("fairness", fair)
    print("importance", imp.sort_values(ascending=False).round(4).to_dict())

    # ---- persist the chosen model with its metadata (model card stub) ----
    joblib.dump(hgb, MOD / "best_model_EXP-05.joblib")
    meta = {"experiment_id": "EXP-05", "data_version": dv, "code_version": tracking.code_version(),
            "inputs": list(Xtr.columns), "target": "income >50K (1) vs <=50K (0)", "threshold": 0.5,
            "test_metrics": df.set_index("id").loc["EXP-05"][["accuracy", "precision", "recall", "f1", "roc_auc"]].to_dict(),
            "intended_use": "Coursework demonstration only. Not for decisions about real people.",
            "known_limitations": "1994 US census data; protected attributes and proxies present; see fairness_by_sex.json."}
    (MOD / "model_metadata.json").write_text(json.dumps(meta, indent=2, default=float))

    # ---- markdown experiment table for the report ----
    lines = ["| ID | Model | CV AUC (±sd) | Acc | Prec | Rec | F1 | Test AUC |", "|---|---|---|---|---|---|---|---|"]
    for r in results:
        lines.append(f"| {r['id']} | {r['model']} | {r['cv_roc_auc']:.3f} ± {r['cv_roc_auc_std']:.3f} | {r['accuracy']:.3f} | "
                     f"{r['precision']:.3f} | {r['recall']:.3f} | {r['f1']:.3f} | {r['roc_auc']:.3f} |")
    (RES / "experiments_table.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
