"""Figures of the paper, drawn from the result files of the pipeline.

Inputs (below ``work_dir/results``):
    test_cells.csv, baseline_cells.csv      per-transfer metrics
    threshold_sweep.csv                     scripts/sweep_gate_threshold.py
    top1_adapted.npy, top1_pretrained.npy   analysis/retrieval_geometry.py
    summary.json                            scripts/evaluate.py
    diagnosis_means.csv                     analysis/error_diagnosis.py
    robustness_means.csv                    analysis/robustness.py

``--extra-cells`` adds systems evaluated outside this repository (a CSV with
columns system, source, target, f1, ap, auc, fpr, r1). Figures are written to
``results/figures``; a figure whose inputs are missing is skipped.
"""
import argparse
import json

import numpy as np
import pandas as pd

from grounded_escalation.config import load_config

COLORS = {"Proposed": "#C0392B", "ExpertFusion": "#7D3C98", "DomURLs_BERT": "#1F618D", "BERT-PhishFinder": "#2E86C1",
          "GramBeddings": "#17A589", "PMANet": "#D4AC0D", "TransURL": "#CA6F1E", "DEPHIDES": "#7F8C8D",
          "StealthPhisher": "#5D6D7E", "Proposed, detector only": "#F5B7B1"}


def style():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "Nimbus Roman", "DejaVu Serif"],
                         "mathtext.fontset": "stix", "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8.5,
                         "legend.fontsize": 7, "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.linewidth": 0.6,
                         "pdf.fonttype": 42, "axes.spines.top": False, "axes.spines.right": False})
    return plt


def all_cells(cfg, extra):
    r = cfg.results_dir()
    ours = pd.read_csv(r / "test_cells.csv")
    ours = ours[(ours.subset == "all") & (ours.system == "Proposed")]
    frames = [ours]
    if (r / "baseline_cells.csv").exists():
        b = pd.read_csv(r / "baseline_cells.csv")
        frames.append(b[b.arm == "equal_data"])
    if extra:
        frames.append(pd.read_csv(extra))
    cells = pd.concat(frames, ignore_index=True)[["system", "source", "target", "f1", "ap", "auc", "fpr", "r1"]]
    order = cells.groupby("system").f1.mean().sort_values(ascending=False).index.tolist()
    order.remove("Proposed")
    return cells, ["Proposed"] + order


def heatmap(plt, cfg, cells, order, out):
    from matplotlib.colors import LinearSegmentedColormap

    transfers = list(cfg.transfers())
    H = np.array([[cells[(cells.system == s) & (cells.source == a) & (cells.target == b)].f1.iloc[0] for a, b in transfers]
                  for s in order])
    fig, ax = plt.subplots(figsize=(7.0, 0.33 * len(order) + 0.3))
    cmap = LinearSegmentedColormap.from_list("blues", ["#F7FBFF", "#9ECAE1", "#2171B5", "#08306B"])
    im = ax.imshow(H, cmap=cmap, vmin=55, vmax=100, aspect="auto")
    best = np.argmax(H, axis=0)
    for i in range(H.shape[0]):
        for j in range(H.shape[1]):
            ax.text(j, i, f"{H[i, j]:.1f}", ha="center", va="center", fontsize=6.2, color="white" if H[i, j] > 86 else "black",
                    fontweight="bold" if best[j] == i else "normal")
    ax.set_yticks(range(len(order)))
    ax.set_yticklabels(order)
    ax.set_xticks(range(len(transfers)))
    ax.set_xticklabels([b for _, b in transfers])
    n_t = len(cfg.targets)
    for k, s in enumerate(cfg.sources):
        ax.text((n_t - 1) / 2 + n_t * k, -1.05, f"Source {s}", ha="center", va="bottom", fontsize=7.5)
        if k:
            ax.axvline(n_t * k - 0.5, color="white", lw=2)
    ax.axhline(0.5, color="black", lw=0.8)
    ax.tick_params(length=0)
    for sp in ax.spines.values():
        sp.set_visible(False)
    cb = fig.colorbar(im, ax=ax, fraction=0.025, pad=0.01)
    cb.set_label("F1 (%)")
    fig.tight_layout()
    fig.savefig(out / "cell_f1_heatmap.pdf", bbox_inches="tight")
    plt.close(fig)


def operating_points(plt, cfg, cells, order, out):
    sweep_file = cfg.results_dir() / "threshold_sweep.csv"
    if not sweep_file.exists():
        return
    means = cells.groupby("system")[["f1", "fpr"]].mean()
    sweep = pd.read_csv(sweep_file)
    fig, axs = plt.subplots(1, 2, figsize=(7.0, 3.0))
    ax = axs[0]
    for s in order:
        r = means.loc[s]
        ax.scatter(r.fpr, r.f1, s=40 if s == "Proposed" else 24, color=COLORS.get(s, "#999999"), zorder=3,
                   edgecolor="black" if s == "Proposed" else "none", lw=0.6)
        ax.annotate(s, (r.fpr, r.f1), xytext=(5, 2), textcoords="offset points", fontsize=6.4)
    ax.set_xlabel("False-positive rate (%)")
    ax.set_ylabel("F1 (%)")
    ax.set_title("(a) Mean over 15 transfers", loc="left")
    ax.grid(alpha=0.25, lw=0.4)
    ax = axs[1]
    base = sweep[sweep.llm_input.str.startswith("--")].iloc[0]
    ax2 = ax.twinx()
    ax2.spines["right"].set_visible(True)
    for label, color in (("URL only", "#7F8C8D"), ("URL + retrieved examples", COLORS["Proposed"])):
        g = sweep[sweep.llm_input == label].sort_values("escalated")
        x = [0] + g.escalated.tolist()
        ax.plot(x, [base.f1] + g.f1.tolist(), "-o", ms=3, color=color, label=f"F1, {label}")
        ax2.plot(x, [base.fpr] + g.fpr.tolist(), ":s", ms=2.5, color=color, label=f"FPR, {label}")
    if "DomURLs_BERT" in means.index:
        ax.axhline(means.loc["DomURLs_BERT"].f1, color=COLORS["DomURLs_BERT"], ls="--", lw=0.8, label="F1, DomURLs_BERT")
    ax.set_xlabel("URLs escalated to the LLM (%)")
    ax.set_ylabel("F1 (%)")
    ax2.set_ylabel("False-positive rate (%)")
    ax.set_title("(b) Escalation budget", loc="left")
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="upper center", bbox_to_anchor=(0.5, -0.24), ncol=2, frameon=False, fontsize=6)
    ax.grid(alpha=0.25, lw=0.4)
    fig.tight_layout()
    fig.savefig(out / "operating_points.pdf", bbox_inches="tight")
    plt.close(fig)


def retrieval_llm(plt, cfg, out):
    r = cfg.results_dir()
    if not (r / "top1_adapted.npy").exists():
        return
    summary = json.loads((r / "summary.json").read_text())
    fig, axs = plt.subplots(1, 2, figsize=(7.0, 2.5), gridspec_kw={"width_ratios": [1.25, 1]})
    ax = axs[0]
    grid = np.round(np.arange(0.40, 1.001, 0.01), 2)
    for space, color, label in (("adapted", "#1F618D", "Adapted contrastive space"),
                                ("pretrained", COLORS["Proposed"], "Pre-trained space (used for retrieval)")):
        v, n = np.unique(np.round(np.load(r / f"top1_{space}.npy"), 2), return_counts=True)
        counts = dict(zip(v, n))
        y = np.maximum(np.array([counts.get(g, 0) for g in grid], float), 0.8)
        ax.fill_between(grid, y, 0.8, step="mid", color=color, alpha=0.55, label=label, lw=0)
        ax.step(grid, y, where="mid", color=color, lw=0.8)
    ax.set_yscale("log")
    ax.set_xlabel("Cosine similarity of the nearest corpus URL")
    ax.set_ylabel("Escalated test URLs")
    ax.set_title("(a) Nearest-neighbour similarity", loc="left")
    ax.legend(frameon=False, loc="upper left")
    ax = axs[1]
    keys, x, w = ["recall", "specificity", "accuracy"], np.arange(3), 0.36
    for j, (mode, color, label) in enumerate((("url_only", "#AEB6BF", "URL only"),
                                              ("grounded", COLORS["Proposed"], "URL + retrieved examples"))):
        acc = summary[f"test_llm_on_escalated_{mode}"]
        bars = ax.bar(x - w / 2 + j * w, [acc[k] for k in keys], w * 0.95, color=color, label=label)
        for b in bars:
            ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.8, f"{b.get_height():.1f}", ha="center", fontsize=6.3)
    ax.set_xticks(x)
    ax.set_xticklabels(["Recall", "Specificity", "Accuracy"])
    ax.set_ylim(50, 100)
    ax.set_ylabel("%")
    ax.set_title("(b) LLM on escalated test URLs", loc="left")
    ax.legend(frameon=False, loc="upper right", fontsize=6.3)
    fig.tight_layout()
    fig.savefig(out / "retrieval_llm.pdf", bbox_inches="tight")
    plt.close(fig)


def error_diagnosis(plt, cfg, out):
    f = cfg.results_dir() / "diagnosis_means.csv"
    if not f.exists():
        return
    dm = pd.read_csv(f)
    systems = list(dict.fromkeys(dm.system))
    fig, axs = plt.subplots(1, 2, figsize=(7.0, 2.4))
    panels = ((axs[0], "shape", ["bare", "bare+query", "path", "path+query"], "fpr", "(a) False-positive rate by URL shape"),
              (axs[1], "exposure", ["in source train", "in corpus only", "unseen"], "fnr", "(b) False-negative rate by domain exposure"))
    for ax, kind, groups, metric, title in panels:
        x, w = np.arange(len(groups)), 0.82 / len(systems)
        for i, s in enumerate(systems):
            v = [dm[(dm.kind == kind) & (dm.group == g) & (dm.system == s)][metric].iloc[0] for g in groups]
            ax.bar(x - 0.41 + w / 2 + i * w, v, w * 0.92, color=COLORS.get(s, "#999999"), label=s)
        ax.set_xticks(x)
        ax.set_xticklabels(groups)
        ax.set_ylabel("%")
        ax.set_title(title, loc="left")
        ax.grid(axis="y", alpha=0.25, lw=0.4)
    h, lab = axs[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="upper center", ncol=len(systems), frameon=False, fontsize=6.6, bbox_to_anchor=(0.5, 1.07))
    fig.tight_layout()
    fig.savefig(out / "error_diagnosis.pdf", bbox_inches="tight")
    plt.close(fig)


def robustness(plt, cfg, out):
    f = cfg.results_dir() / "robustness_means.csv"
    if not f.exists():
        return
    rb = pd.read_csv(f)
    variants = list(dict.fromkeys(rb.variant))
    fig, axs = plt.subplots(1, 2, figsize=(7.0, 2.6))
    x, w = np.arange(len(variants)), 0.4
    for ax, metric, title in ((axs[0], "f1", "(a) F1 (%)"), (axs[1], "fpr", "(b) False-positive rate (%)")):
        for i, (system, color, label) in enumerate((("detector", "#AEB6BF", "Detector only"),
                                                    ("final", COLORS["Proposed"], "Proposed (full)"))):
            v = [rb[(rb.variant == q) & (rb.system == system)][metric].iloc[0] for q in variants]
            ax.bar(x - w / 2 + i * w, v, w, color=color, label=label)
        ax.set_xticks(x)
        ax.set_xticklabels([q.replace("_", " ") for q in variants], rotation=40, ha="right")
        ax.set_title(title, loc="left")
        ax.grid(axis="y", alpha=0.25, lw=0.4)
    axs[0].legend(frameon=False, fontsize=6.3)
    fig.tight_layout()
    fig.savefig(out / "robustness.pdf", bbox_inches="tight")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--extra-cells", default=None)
    a = ap.parse_args()
    cfg = load_config(a.config)
    plt = style()
    out = cfg.results_dir() / "figures"
    out.mkdir(parents=True, exist_ok=True)
    cells, order = all_cells(cfg, a.extra_cells)
    heatmap(plt, cfg, cells, order, out)
    operating_points(plt, cfg, cells, order, out)
    retrieval_llm(plt, cfg, out)
    error_diagnosis(plt, cfg, out)
    robustness(plt, cfg, out)
    print("figures written to", out)


if __name__ == "__main__":
    main()
