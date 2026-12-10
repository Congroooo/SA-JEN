"""Rebuild the paper's control tables and result panels from aggregate CSVs."""

import argparse
import csv
from pathlib import Path
from statistics import mean

import matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot as plt


DATA = Path(__file__).resolve().parents[1] / "data"
COHORTS = ("BCIC2A", "MI4", "Pan2025")
ENCODERS = ("ADFCNN-derived", "IFNet V2", "EEGNet", "FBCNet", "TCFormer", "EEG Conformer")
CONTROLS = ("Global", "Pooled", "DROOff", "MaskOff", "Supervised")


def read(data, name):
    with (data / (name + ".csv")).open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def encoder(name):
    return "ADFCNN-derived" if name == "Long" else name


def values(row, fields):
    return [float(row[field]) for field in fields.split()]


def out_table(out, name, header, rows):
    with (out / (name + ".csv")).open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(header.split())
        for row in rows:
            if len(row) != len(header.split()):
                raise ValueError(f"{name}: unexpected table row width")
            writer.writerow([f"{v:.2f}" if isinstance(v, float) else v for v in row])


def control_tables(data, out):
    branch = read(data, "branch_ablation75")
    fields = "task_only adapted_reve_only joint vs_task_pp vs_task_low vs_task_high vs_reve_pp vs_reve_low vs_reve_high"
    out_table(out, "table03", "dataset encoder " + fields,
              ([r["dataset"], r["encoder"], *values(r, fields)] for r in branch))

    index = {(r["dataset"], encoder(r["backbone"]), int(r["reve_weight_pct"]), r["control"]): r
             for r in read(data, "component_table_values")}
    for weight, name, details in ((75, "table04", False), (75, "tableS14", True), (50, "tableS15", True)):
        rows = []
        fields = "control_acc_pct full_minus_control_pp ci95_low_pp ci95_high_pp" if details else "full_minus_control_pp"
        for ds in COHORTS:
            for model in (*ENCODERS, "Mean"):
                controls = [index[ds, model, weight, control] for control in CONTROLS]
                rows.append([ds, model, float(controls[0]["full_acc_pct"]),
                             *(v for r in controls for v in values(r, fields))])
        header = " ".join(f"{c}_{field}" for c in CONTROLS for field in fields.split())
        out_table(out, name, "dataset encoder full_acc_pct " + header, rows)

    full = {(r["dataset"], encoder(r["backbone"]), r["fusion"]): r
            for r in read(data, "full_session_readout_comparison") if float(r["reve_weight_pct"]) == 75}
    rows = []
    for ds in COHORTS:
        group = []
        for model in ENCODERS:
            score, sep = (full[ds, model, method] for method in ("score_average", "separable"))
            j, f = values(score, "joint_acc_pct fusion_acc_pct")
            j2, s = values(sep, "joint_acc_pct fusion_acc_pct")
            if abs(j - j2) > 1e-8:
                raise ValueError("Joint readout endpoints differ")
            result = (j, f, s, j-f, j-s)
            rows.append([ds, model, *result])
            group.append(result)
        rows.append([ds, "Mean", *map(mean, zip(*group))])
    out_table(out, "table05", "dataset encoder joint_pct fusion_pct separable_pct joint_minus_fusion_pp joint_minus_separable_pp", rows)

    endpoints = {(r["dataset"], encoder(r["backbone"])): r for r in read(data, "matched_readout_endpoints75")}
    contrasts = {(r["dataset"], encoder(r["backbone"])): r for r in read(data, "matched_readout_comparison")
                 if (r["metric"], r["contrast"]) == ("acc", "fusion_vs_joint_adapted")}
    columns = "cross_joint cross_fusion cross_change within_joint within_fusion within_change joint_gap fusion_gap gap_reduction"
    detail, summary = [], []
    for ds in COHORTS:
        group = []
        for model in ENCODERS:
            cj, cf, wj, wf = values(endpoints[ds, model], "cross_joint_pct cross_fusion_pct within_joint_pct within_fusion_pct")
            gj, gf = wj-cj, wf-cf
            row = [cj, cf, cf-cj, wj, wf, wf-wj, gj, gf, gj-gf]
            expected = values(contrasts[ds, model], "cross_mean_pp same_mean_pp gap_reduction_mean_pp")
            if any(abs(row[i]-v) > 1e-8 for i, v in zip((2, 5, 8), expected)):
                raise ValueError("Matched-query contrasts do not agree with endpoints")
            detail.append([ds, model, *row])
            group.append(row)
        averages = list(map(mean, zip(*group)))
        summary.append([ds, *averages])
        detail.append([ds, "Mean", *averages])
    out_table(out, "table06", "dataset " + columns, summary)
    out_table(out, "tableS08", "dataset encoder " + columns, detail)
    fields = "original downstream_lora external external_minus_lora_pp"
    ifnet = read(data, "downstream_lora_ifnet")
    ci = "external_minus_lora_low external_minus_lora_high lora_minus_original_pp lora_minus_original_low lora_minus_original_high"
    out_table(out, "tableS11", f"reve_weight_pct dataset {fields} {ci}",
              ([r["reve_weight_pct"], r["dataset"], *values(r, fields+" "+ci)] for r in ifnet))
    others = read(data, "downstream_lora_additional_encoders")
    for weight, name in ((75, "tableS12"), (50, "tableS13")):
        out_table(out, name, f"dataset encoder {fields} ci95_low ci95_high",
                  ([r["dataset"], encoder(r["model"]), *values(r, fields+" ci95_low ci95_high")]
                   for r in others if float(r["reve_weight_pct"]) == weight))


def forest(out, stem, points, xlabel):
    fig, axes = plt.subplots(1, 3, figsize=(8.3, 2.6), sharex=True, sharey=True, layout="constrained")
    if len(points) != 18:
        raise ValueError(f"{stem}: expected six encoders in each of three cohorts")
    for ax, ds in zip(axes, COHORTS):
        ax.set_title(ds, loc="left")
        ax.axvline(0, color="0.5", linestyle="--", linewidth=.8)
        for y, model in enumerate(ENCODERS):
            value, low, high = points[ds, model]
            ax.errorbar(value, y, xerr=[[value-low], [high-value]], fmt="o",
                        color="#28668c" if value >= 0 else "#945467", capsize=2)
        ax.set_yticks(range(6), ENCODERS)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].invert_yaxis()
    fig.supxlabel(xlabel)
    for fmt in ("pdf", "svg"):
        fig.savefig(out / f"{stem}.{fmt}")
    plt.close(fig)


def plot_controls(data, out):
    ifnet = read(data, "downstream_lora_ifnet")
    points = {(r["dataset"], "IFNet V2"): values(r, "external_minus_lora_pp external_minus_lora_low external_minus_lora_high")
              for r in ifnet if float(r["reve_weight_pct"]) == 75}
    points.update({(r["dataset"], encoder(r["model"])): values(r, "external_minus_lora_pp ci95_low ci95_high")
                   for r in read(data, "downstream_lora_additional_encoders") if float(r["reve_weight_pct"]) == 75})
    points.update({(r["dataset"], "ADFCNN-derived"): values(r, "acc_diff_pp ci95_low_pp ci95_high_pp")
                   for r in read(data, "downstream_lora_adfcnn_contrasts")
                   if (r["readout"], r["method"], r["reference"]) == ("joint_75", "Adapted", "Original FT60")})
    out_table(out, "figure05_values", "dataset encoder estimate_pp ci95_low_pp ci95_high_pp",
              ([ds, m, *points[ds, m]] for ds in COHORTS for m in ENCODERS))
    forest(out, "figure05_adaptation_comparison", points, "Joint ACC: external adaptation minus early-session LoRA (pp)")
    adaptation = {(r["dataset"], encoder(r["task_encoder"])): values(r, "estimate_pp ci95_low_pp ci95_high_pp")
                  for r in read(data, "later_session_adaptation_effects")}
    forest(out, "figureS01_later_session_adaptation", adaptation, "Adapted minus original REVE (pp)")

    confusion = read(data, "class_confusion_shifts")
    limit = max(abs(float(r["adapted_minus_original_pp"])) for r in confusion)
    fig, axes = plt.subplots(1, 3, figsize=(8.3, 3.1), layout="constrained")
    for ax, ds in zip(axes, COHORTS):
        cells = {(r["true_class"], r["predicted_class"]): float(r["adapted_minus_original_pp"])
                 for r in confusion if r["dataset"] == ds}
        labels = list(dict.fromkeys(t for t, _ in cells))
        mat = [[cells[t, p] for p in labels] for t in labels]
        im = ax.imshow(mat, cmap="RdBu_r", vmin=-limit, vmax=limit)
        ax.set(xticks=range(len(labels)), yticks=range(len(labels)), xticklabels=labels, yticklabels=labels,
               title=ds, xlabel="Predicted", ylabel="True")
        ax.tick_params(axis="x", labelrotation=30)
        for i, row in enumerate(mat):
            for j, value in enumerate(row):
                ax.text(j, i, f"{value:+.1f}", ha="center", va="center",
                        color="white" if abs(value) > .65*limit else "black")
    fig.colorbar(im, ax=axes, shrink=.8, label="Adapted minus original REVE (pp)")
    for fmt in ("pdf", "svg"):
        fig.savefig(out / f"figure06_confusion_shifts.{fmt}")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DATA)
    parser.add_argument("--output-dir", type=Path, default=DATA.parent / "rendered" / "paper_controls")
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    control_tables(args.data_dir, args.output_dir)
    plot_controls(args.data_dir, args.output_dir)


if __name__ == "__main__":
    main()
