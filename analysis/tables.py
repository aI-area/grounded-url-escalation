"""Per-transfer result tables (CSV and LaTeX).

Writes to ``results/tables``:
    cells_<metric>.csv / .tex   every system on every transfer, best value in bold
    corpus_effect.csv / .tex    each baseline trained on the source only and with the corpus

Inputs: ``results/test_cells.csv``, ``results/baseline_cells.csv`` and, with
``--extra-cells``, systems evaluated outside this repository.
"""
import argparse

import pandas as pd

from grounded_escalation.config import load_config

NAMES = {"f1": "F1 (\\%)", "ap": "average precision (\\%)", "auc": "ROC AUC (\\%)",
         "fpr": "false-positive rate (\\%; lower is better)", "r1": "recall at 1\\% FPR (\\%)"}


def tex_escape(s):
    return s.replace("_", "\\_")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--extra-cells", default=None)
    a = ap.parse_args()
    cfg = load_config(a.config)
    r = cfg.results_dir()
    out = r / "tables"
    out.mkdir(parents=True, exist_ok=True)
    ours = pd.read_csv(r / "test_cells.csv")
    ours = ours[(ours.subset == "all") & (ours.system == "Proposed")].assign(arm="equal_data")
    base = pd.read_csv(r / "baseline_cells.csv")
    frames = [ours, base]
    if a.extra_cells:
        frames.append(pd.read_csv(a.extra_cells).assign(arm="equal_data"))
    cells = pd.concat(frames, ignore_index=True)
    eq = cells[cells.arm == "equal_data"]
    order = ["Proposed"] + [s for s in eq.groupby("system").f1.mean().sort_values(ascending=False).index if s != "Proposed"]
    transfers = list(cfg.transfers())

    for metric, title in NAMES.items():
        lower = metric == "fpr"
        piv = eq.pivot_table(index=["source", "target"], columns="system", values=metric).loc[transfers, order]
        piv.loc[("Mean", ""), :] = piv.mean()
        piv.round(2).to_csv(out / f"cells_{metric}.csv")
        lines = [r"\begin{table}[H]", r"\centering",
                 rf"\caption{{Per-transfer {title} of every system with the labelled corpus. Best value per transfer in bold.}}",
                 rf"\label{{tab:cells_{metric}}}", r"\scriptsize", r"\begin{tabular}{ll" + "r" * len(order) + "}", r"\toprule",
                 "Source & Target & " + " & ".join(rf"\rotatebox{{70}}{{{tex_escape(s)}}}" for s in order) + r" \\", r"\midrule"]
        for k, ((s, t), row) in enumerate(piv.iterrows()):
            best = row.min() if lower else row.max()
            vals = [rf"\textbf{{{v:.2f}}}" if abs(v - best) < 1e-9 else f"{v:.2f}" for v in row]
            if s == "Mean":
                lines.append(r"\midrule")
                lines.append(r"\multicolumn{2}{l}{Mean} & " + " & ".join(vals) + r" \\")
            else:
                lines.append((s if k % len(cfg.targets) == 0 else "") + f" & {t} & " + " & ".join(vals) + r" \\")
        lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
        (out / f"cells_{metric}.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")

    rec = []
    for system, g in base.groupby("system"):
        so = g[g.arm == "source_only"].set_index(["source", "target"])
        ed = g[g.arm == "equal_data"].set_index(["source", "target"])
        if so.empty or ed.empty:
            continue
        row = {"system": system}
        for m in ("f1", "ap", "fpr", "r1"):
            row[f"{m}_source_only"] = so[m].mean()
            row[f"{m}_delta"] = ed[m].mean() - so[m].mean()
        row["transfers_improved"] = int((ed.f1 > so.f1.loc[ed.index]).sum())
        rec.append(row)
    effect = pd.DataFrame(rec).sort_values("f1_delta", ascending=False).round(2)
    effect.to_csv(out / "corpus_effect.csv", index=False)
    lines = [r"\begin{table}[H]", r"\centering",
             r"\caption{Mean results of each baseline trained on the source only and with the labelled corpus. $\Delta$: corpus minus source only.}",
             r"\label{tab:corpus_effect}", r"\scriptsize", r"\begin{tabular}{l rr rr rr rr r}", r"\toprule",
             r" & \multicolumn{2}{c}{F1} & \multicolumn{2}{c}{AP} & \multicolumn{2}{c}{FPR$\downarrow$} & \multicolumn{2}{c}{R@1\%} & \\",
             r"Model & source only & $\Delta$ & source only & $\Delta$ & source only & $\Delta$ & source only & $\Delta$ & Improved \\",
             r"\midrule"]
    for _, row in effect.iterrows():
        vals = " & ".join(f"{row[f'{m}_source_only']:.2f} & {row[f'{m}_delta']:+.2f}" for m in ("f1", "ap", "fpr", "r1"))
        lines.append(f"{tex_escape(row.system)} & {vals} & {int(row.transfers_improved)}/{len(transfers)}" + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    (out / "corpus_effect.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("tables written to", out)


if __name__ == "__main__":
    main()
