"""Exploratory data analysis: summary numbers (results/eda_summary.json) and 5 figures (figures/eda_*.png).
Run: python -m src.eda
"""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .data import CATEGORICAL, NUMERIC, ROOT, TARGET, load_raw

FIG = ROOT / "figures"
RES = ROOT / "results"
BLUE, ORANGE, GREY = "#0B4DC7", "#F68B28", "#8A97A6"
plt.rcParams.update({"font.family": "Arial", "font.size": 10, "axes.spines.top": False, "axes.spines.right": False})


def main():
    FIG.mkdir(exist_ok=True); RES.mkdir(exist_ok=True)
    train, test = load_raw()
    df = train
    y = (df[TARGET] == ">50K").astype(int)

    summary = {
        "train_shape": list(train.shape), "test_shape": list(test.shape),
        "numeric": NUMERIC, "categorical": CATEGORICAL,
        "missing_train": {k: int(v) for k, v in df.isna().sum().items() if v},
        "missing_test": {k: int(v) for k, v in test.isna().sum().items() if v},
        "rows_with_any_missing_train": int(df.isna().any(axis=1).sum()),
        "duplicates_train": int(df.duplicated().sum()),
        "positive_rate_train": round(float(y.mean()), 4),
        "positive_rate_test": round(float((test[TARGET] == ">50K").mean()), 4),
        "skew": df[NUMERIC].skew().round(2).to_dict(),
        "zero_share": {c: round(float((df[c] == 0).mean()), 3) for c in ["capital-gain", "capital-loss"]},
        "capital_gain_99999": int((df["capital-gain"] == 99999).sum()),
        "cardinality": {c: int(df[c].nunique()) for c in CATEGORICAL},
        "corr_with_target": df[NUMERIC].assign(y=y).corr()["y"].drop("y").round(3).to_dict(),
        "pos_rate_by_sex": df.assign(y=y).groupby("sex")["y"].mean().round(3).to_dict(),
        "pos_rate_workclass_missing": df.assign(y=y).groupby(df["workclass"].isna())["y"].mean().round(3)
                                        .rename({True: "missing", False: "present"}).to_dict(),
        "pos_rate_by_marital": df.assign(y=y).groupby("marital-status")["y"].mean().round(3).to_dict(),
    }
    (RES / "eda_summary.json").write_text(json.dumps(summary, indent=2))

    # 1. Class balance
    fig, ax = plt.subplots(figsize=(4, 3))
    counts = df[TARGET].value_counts().reindex(["<=50K", ">50K"])
    ax.bar(counts.index, counts.values, color=[GREY, BLUE])
    for i, v in enumerate(counts.values):
        ax.text(i, v, f"{v:,}\n({v / len(df):.0%})", ha="center", va="bottom", fontsize=9)
    ax.set_ylabel("Training rows"); ax.set_title("Target is imbalanced (24% >50K)")
    ax.set_ylim(0, counts.max() * 1.2)
    fig.tight_layout(); fig.savefig(FIG / "eda_1_class_balance.png", dpi=200); plt.close(fig)

    # 2. Age and hours by income
    fig, axes = plt.subplots(1, 2, figsize=(8, 3))
    for ax, col, bins in [(axes[0], "age", range(17, 91, 3)), (axes[1], "hours-per-week", range(0, 100, 4))]:
        ax.hist(df.loc[y == 0, col], bins=bins, color=GREY, alpha=0.8, label="<=50K", density=True)
        ax.hist(df.loc[y == 1, col], bins=bins, color=BLUE, alpha=0.7, label=">50K", density=True)
        ax.set_xlabel(col); ax.set_ylabel("Density")
    axes[0].legend(frameon=False)
    axes[0].set_title("Higher earners are older"); axes[1].set_title("...and work longer hours")
    fig.tight_layout(); fig.savefig(FIG / "eda_2_age_hours.png", dpi=200); plt.close(fig)

    # 3. Capital-gain skew: raw vs log1p of non-zero values
    fig, axes = plt.subplots(1, 2, figsize=(8, 3))
    cg = df["capital-gain"]
    axes[0].hist(cg, bins=50, color=ORANGE); axes[0].set_yscale("log")
    axes[0].set_title(f"capital-gain: {(cg == 0).mean():.0%} zeros, skew {cg.skew():.1f}")
    axes[0].set_xlabel("capital-gain (USD)"); axes[0].set_ylabel("Rows (log scale)")
    axes[1].hist(np.log1p(cg[cg > 0]), bins=40, color=BLUE)
    axes[1].set_title("log1p of the non-zero values"); axes[1].set_xlabel("log1p(capital-gain)")
    fig.tight_layout(); fig.savefig(FIG / "eda_3_capital_gain_skew.png", dpi=200); plt.close(fig)

    # 4. Correlation heatmap (numeric + target)
    corr = df[NUMERIC].assign(income=y).corr()
    fig, ax = plt.subplots(figsize=(5.2, 4.4))
    im = ax.imshow(corr, cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_xticks(range(len(corr)), corr.columns, rotation=45, ha="right"); ax.set_yticks(range(len(corr)), corr.columns)
    for i in range(len(corr)):
        for j in range(len(corr)):
            ax.text(j, i, f"{corr.iat[i, j]:.2f}", ha="center", va="center", fontsize=8,
                    color="white" if abs(corr.iat[i, j]) > 0.5 else "black")
    ax.set_title("Numeric correlations: fnlwgt is ~0 with income")
    fig.colorbar(im, ax=ax, fraction=0.046)
    fig.tight_layout(); fig.savefig(FIG / "eda_4_correlation.png", dpi=200); plt.close(fig)

    # 5. Positive rate by category (missingness, marital status, education)
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.4), gridspec_kw={"width_ratios": [1.3, 2.2, 3]})
    d = df.assign(y=y)
    wc = d.groupby(d["workclass"].fillna("? (missing)"))["y"].mean()
    wc = wc[[i for i in wc.index if i in ("Private", "? (missing)")]]
    axes[0].bar(["Private", "Missing"], wc.reindex(["Private", "? (missing)"]).values,
                color=[GREY, ORANGE])
    axes[0].set_title("Missing workclass"); axes[0].set_ylabel("Share >50K")
    ms = d.groupby("marital-status")["y"].mean().sort_values()
    axes[1].barh(ms.index, ms.values, color=[BLUE if "Married-civ" in i or "AF" in i else GREY for i in ms.index])
    axes[1].set_title("Marital status")
    ed = d.groupby("education-num")["y"].mean()
    axes[2].plot(ed.index, ed.values, marker="o", color=BLUE)
    axes[2].set_xlabel("education-num (1 = preschool, 16 = doctorate)", fontsize=9); axes[2].set_title("Education level")
    fig.suptitle("Share earning >50K by group", fontsize=11)
    fig.tight_layout(); fig.savefig(FIG / "eda_5_rates_by_group.png", dpi=200); plt.close(fig)

    print(json.dumps(summary, indent=1)[:1500])


if __name__ == "__main__":
    main()
