#!/usr/bin/env python3
"""Regenerate the manuscript's BCI Figures 9, 10 and 12 from the stored
per-split results, excluding the DA-CBR support refit and the Poisson deviance.

Run from the repository root after the pipeline has produced results/bci/:
    python src/make_paper_figures.py

It reads results/bci/real_BCI_raw.csv and results/bci/real_BCI_predictions.csv
and writes fig14_BCI_paired_differences.png, fig11_BCI_split_diagnostics.png and
fig17_BCI_calibration_tail_error.png into results/figures/. The plotting style and
the Nadeau-Bengio / calibration logic are taken from the main pipeline so the
figures match those produced by dacbr_pipeline.py."""
import numpy as np
import pandas as pd
from pathlib import Path
from scipy import stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams.update({
    "savefig.dpi": 200, "savefig.bbox": "tight",
    "figure.facecolor": "white", "axes.facecolor": "white",
    "font.size": 10, "axes.titlesize": 13, "axes.titleweight": "semibold",
    "axes.labelsize": 10, "axes.edgecolor": "#444444", "axes.linewidth": 0.8,
    "axes.spines.top": False, "axes.spines.right": False, "axes.axisbelow": True,
    "xtick.labelsize": 8, "ytick.labelsize": 9, "legend.frameon": False,
    "legend.fontsize": 8, "grid.color": "#d9d9d9", "grid.linewidth": 0.7,
})

_MU_MIN = 1e-8
REFIT_LABEL = "DA-CBR support + NB2 refit"
NULL_LABEL = "NB2 intercept-only"
# Refit dropped from the label order entirely so it never appears anywhere.
ALL_METHOD_LABELS = ["DA-CBR", "NB MCP+ridge", "NB SCAD+ridge", "NB Lasso",
                     "NB Elastic Net", "NB Ridge", NULL_LABEL]
_METHOD_COLORS = {
    "DA-CBR": "#1b9e77", "NB Lasso": "#7570b3", "NB Elastic Net": "#e7298a",
    "NB Ridge": "#66a61e", "NB MCP+ridge": "#1f78b4", "NB SCAD+ridge": "#a6761d",
    NULL_LABEL: "#999999",
}
EXCLUDE = (REFIT_LABEL,)


def _color_for(method):
    return _METHOD_COLORS.get(method, "#333333")


def _ordered_methods(present, exclude=()):
    present = set(present)
    out = [m for m in ALL_METHOD_LABELS if m in present and m not in exclude]
    return out + sorted(m for m in present if m not in ALL_METHOD_LABELS and m not in exclude)


SRC = Path("results/bci")
OUT = Path("results/figures")
OUT.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------- Figure 10
def plot_real_split_diagnostics(raw, outpath, dataset_label="BCI ecological tree counts"):
    raw = raw[~raw.method.isin(EXCLUDE)].copy()
    methods = _ordered_methods(raw["method"])
    specs = [("nb_nll", "held-out NB2 NLL", False),
             ("mae", "MAE", True),
             ("n_active", "active predictors", True)]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.8), squeeze=False)
    for ax, (metric, ylabel, log_y) in zip(axes.flat, specs):
        vals = [pd.to_numeric(raw.loc[raw.method.eq(m), metric], errors="coerce").dropna().to_numpy()
                for m in methods]
        bp = ax.boxplot(vals, patch_artist=True, showfliers=True, tick_labels=methods)
        for box, method in zip(bp["boxes"], methods):
            box.set_facecolor(_color_for(method)); box.set_alpha(0.70)
        ax.set_xticklabels(methods, rotation=38, ha="right")
        if log_y and metric != "n_active":
            ax.set_yscale("log")
        ax.set_ylabel(ylabel); ax.grid(axis="y", which="both", alpha=0.3)
        if metric == "n_active":
            ax.set_ylim(bottom=0)
            ax.set_ylabel("selected predictors (count)")
    fig.suptitle(f"{dataset_label}: split-level performance and stability", fontsize=14, fontweight="semibold")
    fig.tight_layout(rect=[0, 0, 1, 0.95]); fig.savefig(outpath, dpi=220); plt.close(fig)
    print("wrote", outpath)


# ---------------------------------------------------------------- Figure 9
def plot_real_paired_differences(raw, outpath, dataset_label="BCI"):
    raw = raw[~raw.method.isin(EXCLUDE)].copy()
    methods = _ordered_methods(raw.method, exclude=("DA-CBR",))
    metrics = [
        ("nb_nll", "other - DA-CBR NB2 NLL", False),
        ("nb_nll_common_phi", "other - DA-CBR common-phi NLL", False),
        ("mae", "other - DA-CBR MAE", True),
        ("rmse", "other - DA-CBR RMSE", True),
        ("msle", "other - DA-CBR MSLE", False),
    ]
    ref = raw[raw.method.eq("DA-CBR")][["split"] + [m[0] for m in metrics]].set_index("split")
    fig, axes = plt.subplots(2, 3, figsize=(14, 3.2 + 0.45 * len(methods)), squeeze=False)
    flat = axes.flat
    for ax, (metric, xlabel, heavy) in zip(flat, metrics):
        rows = []
        for method in methods:
            oth = raw[raw.method.eq(method)][["split", metric]].set_index("split")
            z = oth.join(ref[[metric]], lsuffix="_other", rsuffix="_dacbr", how="inner").dropna()
            d = (z[f"{metric}_other"] - z[f"{metric}_dacbr"]).to_numpy(float)
            if len(d):
                so = raw[raw.method.eq(method)]
                r_ = (float(so["n_test"].median()) / float(so["n_train"].median())
                      if {"n_test", "n_train"} <= set(so.columns) else 0.0)
                se = float(np.std(d, ddof=1) * np.sqrt(1.0 / len(d) + r_)) if len(d) > 1 else 0.0
                rows.append((method, float(np.mean(d)),
                             float(stats.t.ppf(0.975, max(len(d) - 1, 1))) * se))
        rows.reverse(); y = np.arange(len(rows))
        for yi, (method, mean, ci) in enumerate(rows):
            ax.errorbar(mean, yi, xerr=ci, fmt="o", color=_color_for(method), capsize=3, ms=5, lw=1.1)
        ax.axvline(0.0, color="#444444", ls="--", lw=0.9)
        ax.set_yticks(y, [r[0] for r in rows]); ax.set_xlabel(xlabel); ax.grid(axis="x", alpha=0.3)
        if heavy: ax.set_xscale("symlog", linthresh=1.0)
    for j in range(len(metrics), len(list(axes.flat))):
        axes.flat[j].set_visible(False)
    fig.suptitle(f"{dataset_label} paired split differences relative to DA-CBR", fontsize=13, fontweight="semibold")
    fig.tight_layout(rect=[0, 0, 1, 0.95]); fig.savefig(outpath, dpi=200); plt.close(fig)
    print("wrote", outpath)


# ---------------------------------------------------------------- Figure 12
def _poisson_deviance_values(y, mu):  # retained only for parity; unused in plot
    return None


def calibration_tail_analysis(predictions, tail_quantile=0.90, n_bins=6):
    d = predictions.copy()
    d["y_true"] = pd.to_numeric(d["y_true"], errors="coerce")
    d["mu_pred"] = pd.to_numeric(d["mu_pred"], errors="coerce").clip(lower=_MU_MIN)
    d = d[np.isfinite(d["y_true"]) & np.isfinite(d["mu_pred"])].copy()
    d["log_y"] = np.log1p(d["y_true"]); d["log_mu"] = np.log1p(d["mu_pred"])
    d["abs_log_error"] = np.abs(d["log_y"] - d["log_mu"])
    d["abs_error"] = np.abs(d["y_true"] - d["mu_pred"])
    d["sq_error"] = (d["y_true"] - d["mu_pred"]) ** 2
    threshold = float(d["y_true"].quantile(tail_quantile))
    d["tail"] = d["y_true"] >= threshold
    edges = np.unique(np.quantile(d["y_true"], np.linspace(0, 1, n_bins + 1)))
    if len(edges) < 3:
        edges = np.array([d["y_true"].min(), d["y_true"].median(), d["y_true"].max() + 1e-9])
    d["calibration_bin"] = np.digitize(d["y_true"], edges[1:-1], right=True)
    summary_rows, curve_rows = [], []
    for method, sub in d.groupby("method", sort=True):
        x = sub["log_y"].to_numpy(float); z = sub["log_mu"].to_numpy(float)
        within = (sub.groupby("split")["log_mu"].agg(np.ptp).median() if "split" in sub else np.ptp(z))
        constant_within = bool(within <= 1e-6)
        if len(sub) >= 3 and np.ptp(z) > 1e-6 and not constant_within:
            slope = float(np.polyfit(z, x, 1)[0]); intercept = float(np.mean(x) - slope * np.mean(z))
        else:
            slope, intercept = np.nan, np.nan
        tail = sub[sub["tail"]]
        summary_rows.append({"method": method, "tail_threshold_observed": threshold,
            "tail_mae": float(tail["abs_error"].mean()) if len(tail) else np.nan,
            "tail_rmse": float(np.sqrt(tail["sq_error"].mean())) if len(tail) else np.nan,
            "tail_pred_obs_ratio": float(tail["mu_pred"].mean() / tail["y_true"].mean()) if len(tail) and tail["y_true"].mean() > 0 else np.nan,
            "calibration_slope_log1p": slope})
        for b, g in sub.groupby("calibration_bin", sort=True):
            curve_rows.append({"method": method, "bin": int(b),
                "observed_mean": float(g["y_true"].mean()), "predicted_mean": float(g["mu_pred"].mean())})
    return pd.DataFrame(summary_rows), pd.DataFrame(curve_rows), {"tail_threshold_observed": threshold}


def plot_calibration_tail_analysis(summary, curve, outpath, dataset_label="BCI ecological tree counts"):
    fig, axes = plt.subplots(2, 2, figsize=(12, 8.4), squeeze=False)
    ax = axes[0, 0]
    for method, g in curve.groupby("method", sort=True):
        ax.plot(g["observed_mean"], g["predicted_mean"], marker="o", ms=4, lw=1.3,
                color=_color_for(method), label=method)
    lim = float(max(curve["observed_mean"].max(), curve["predicted_mean"].max(), 1.0) * 1.05)
    ax.plot([0, lim], [0, lim], "--", color="#444444", lw=0.9, label="ideal y=x")
    ax.set(xlabel="mean observed count", ylabel="mean predicted count", title="binned calibration")
    ax.set_xlim(0, lim); ax.set_ylim(0, lim); ax.grid(alpha=0.3); ax.legend(fontsize=7, ncol=2)
    order = summary.sort_values("tail_mae")["method"].tolist()
    x = np.arange(len(order)); indexed = summary.set_index("method")
    for ax, col, ylabel, title in [
        (axes[0, 1], "tail_mae", "tail MAE", "upper-tail absolute error"),
        (axes[1, 0], "tail_rmse", "tail RMSE", "upper-tail squared error")]:
        vals = indexed.loc[order, col].to_numpy(float)
        ax.bar(x, vals, color=[_color_for(m) for m in order], alpha=0.85)
        ax.set_xticks(x, order, rotation=35, ha="right"); ax.set_ylabel(ylabel)
        ax.set_title(title); ax.grid(axis="y", alpha=0.3)
        for xi, v in zip(x, vals):
            if np.isfinite(v): ax.annotate(f"{v:.2f}", (xi, v), ha="center", va="bottom", fontsize=7, rotation=90)
    ax = axes[1, 1]
    vals = indexed.loc[order, "tail_pred_obs_ratio"].to_numpy(float)
    ax.axhline(1.0, color="#d62728", ls="--", lw=1.0, label="ideal ratio = 1")
    ax.bar(x, vals, color=[_color_for(m) for m in order], alpha=0.85)
    ax.set_xticks(x, order, rotation=35, ha="right"); ax.set_ylabel("tail mean predicted / observed")
    ax.set_title("upper-tail calibration ratio"); ax.grid(axis="y", alpha=0.3); ax.legend(fontsize=7)
    for xi, v in zip(x, vals):
        if np.isfinite(v): ax.annotate(f"{v:.2f}", (xi, v), ha="center", va="bottom", fontsize=7, rotation=90)
    fig.suptitle(f"{dataset_label}: calibration and tail-error analysis", fontsize=14, fontweight="semibold")
    fig.tight_layout(rect=[0, 0, 1, 0.95]); fig.savefig(outpath, dpi=220); plt.close(fig)
    print("wrote", outpath)


raw = pd.read_csv(SRC / "real_BCI_raw.csv")
preds = pd.read_csv(SRC / "real_BCI_predictions.csv")
preds = preds[~preds.method.isin(EXCLUDE)].copy()

plot_real_paired_differences(raw, OUT / "fig14_BCI_paired_differences.png")
plot_real_split_diagnostics(raw, OUT / "fig11_BCI_split_diagnostics.png")
summ, curve, meta = calibration_tail_analysis(preds)
plot_calibration_tail_analysis(summ, curve, OUT / "fig17_BCI_calibration_tail_error.png")

# Sanity print: confirm refit and poisson are gone, key numbers hold.
print("\nmethods in raw after filter:", sorted(raw[~raw.method.isin(EXCLUDE)].method.unique()))
print("DA-CBR tail MAE:", round(float(summ.set_index('method').loc['DA-CBR','tail_mae']), 2),
      "ratio:", round(float(summ.set_index('method').loc['DA-CBR','tail_pred_obs_ratio']), 2),
      "threshold:", meta["tail_threshold_observed"])
