"""
生成综合评测图表：
  results/plots/demo.png     — table + 柱状图 + 雷达图（主输出）
  results/plots/cnn_dailymail.png
  results/plots/wmt.png
  results/plots/heatmap.png
用法：python plot.py
"""
import json
import os
import matplotlib
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import numpy as np
import pandas as pd
import seaborn as sns

matplotlib.rcParams["font.family"] = "DejaVu Sans"
os.makedirs("results/plots", exist_ok=True)

SCORES_FILE = "results/scores.json"

MODEL_LABELS = {
    "qwen3-8b":    "Qwen3-8B",
    "deepseek-r1": "DeepSeek-R1\n0528-Qwen3-8B",
    "t5-base":     "T5-base",
}

DATASET_LABELS = {
    "cnn_dailymail": "CNN/DailyMail (Summarization)",
    "wmt":           "WMT19 zh→en (Translation)",
}

METRICS       = ["bleu", "rouge1", "rouge2", "rougeL", "meteor", "bertscore_f1"]
METRIC_LABELS = ["BLEU", "ROUGE-1", "ROUGE-2", "ROUGE-L", "METEOR", "BERTScore"]
COLORS        = ["#4C72B0", "#DD8452", "#55A868"]


def load_scores():
    with open(SCORES_FILE, "r", encoding="utf-8") as f:
        return json.load(f)


def _draw_bar(ax, scores, dataset_key):
    models = list(MODEL_LABELS.keys())
    x = np.arange(len(METRICS))
    width = 0.25

    for i, (model_key, color) in enumerate(zip(models, COLORS)):
        vals = [scores[model_key][dataset_key].get(m, 0) for m in METRICS]
        bars = ax.bar(x + i * width, vals, width,
                      label=list(MODEL_LABELS.values())[i].replace("\n", " "),
                      color=color, alpha=0.85)
        for bar, v in zip(bars, vals):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.003,
                f"{v:.3f}",
                ha="center", va="bottom", fontsize=7,
            )

    ax.set_xticks(x + width)
    ax.set_xticklabels(METRIC_LABELS, fontsize=9)
    ax.set_ylabel("Score", fontsize=10)
    ax.set_ylim(0, min(1.0, ax.get_ylim()[1] * 1.18))
    ax.set_title(DATASET_LABELS[dataset_key], fontsize=12, fontweight="bold", pad=10)
    ax.legend(fontsize=8)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    sns.despine(ax=ax)


def _draw_radar(ax, scores, dataset_key):
    N = len(METRICS)
    angles = np.linspace(0, 2 * np.pi, N, endpoint=False).tolist()
    angles += angles[:1]

    ax.set_theta_offset(np.pi / 2)
    ax.set_theta_direction(-1)
    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(METRIC_LABELS, fontsize=8)
    ax.set_ylim(0, 1)
    ax.set_yticks([0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_yticklabels(["0.2", "0.4", "0.6", "0.8", "1.0"], fontsize=6)
    ax.grid(True, linestyle="--", alpha=0.5)

    for model_key, color in zip(MODEL_LABELS.keys(), COLORS):
        vals = [scores[model_key][dataset_key].get(m, 0) for m in METRICS]
        vals += vals[:1]
        label = MODEL_LABELS[model_key].replace("\n", " ")
        ax.plot(angles, vals, color=color, linewidth=1.5, label=label)
        ax.fill(angles, vals, color=color, alpha=0.15)

    ax.set_title(DATASET_LABELS[dataset_key], fontsize=11, fontweight="bold", pad=15)
    ax.legend(loc="upper right", bbox_to_anchor=(1.35, 1.15), fontsize=8)


def _draw_table(ax, scores):
    ax.axis("off")

    col_labels = ["Model", "Task"] + METRIC_LABELS
    rows = []
    for model_key, model_label in MODEL_LABELS.items():
        for dataset_key in DATASET_LABELS:
            task = "Summarize" if dataset_key == "cnn_dailymail" else "Translate"
            row = [model_label.replace("\n", " "), task]
            for m in METRICS:
                row.append(f"{scores[model_key][dataset_key].get(m, 0):.4f}")
            rows.append(row)

    table = ax.table(
        cellText=rows,
        colLabels=col_labels,
        cellLoc="center",
        loc="center",
    )
    table.auto_set_font_size(False)
    table.set_fontsize(9)
    table.scale(1, 1.6)

    for j in range(len(col_labels)):
        table[(0, j)].set_facecolor("#2c3e50")
        table[(0, j)].set_text_props(color="white", fontweight="bold")

    for i in range(1, len(rows) + 1):
        bg = "#f0f4f8" if i % 2 == 0 else "#ffffff"
        for j in range(len(col_labels)):
            table[(i, j)].set_facecolor(bg)

    ax.set_title("Benchmark Results (n=100)", fontsize=13, fontweight="bold", pad=10)


def plot_demo(scores, out_path):
    fig = plt.figure(figsize=(18, 22))
    gs = gridspec.GridSpec(3, 2, figure=fig,
                           height_ratios=[1, 1.6, 1.6],
                           hspace=0.45, wspace=0.35)

    ax_table = fig.add_subplot(gs[0, :])
    _draw_table(ax_table, scores)

    ax_bar_cnn = fig.add_subplot(gs[1, 0])
    ax_bar_wmt = fig.add_subplot(gs[1, 1])
    _draw_bar(ax_bar_cnn, scores, "cnn_dailymail")
    _draw_bar(ax_bar_wmt, scores, "wmt")

    ax_radar_cnn = fig.add_subplot(gs[2, 0], projection="polar")
    ax_radar_wmt = fig.add_subplot(gs[2, 1], projection="polar")
    _draw_radar(ax_radar_cnn, scores, "cnn_dailymail")
    _draw_radar(ax_radar_wmt, scores, "wmt")

    fig.suptitle("LLM Benchmark: Summarization & Translation", fontsize=16, fontweight="bold", y=0.995)
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved: {out_path}")


def plot_bar(scores, dataset_key, out_path):
    fig, ax = plt.subplots(figsize=(12, 6))
    _draw_bar(ax, scores, dataset_key)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()
    print(f"Saved: {out_path}")


def plot_heatmap(scores, out_path):
    rows = []
    for model_key, model_label in MODEL_LABELS.items():
        for dataset_key, dataset_label in DATASET_LABELS.items():
            row = {"Model": model_label.replace("\n", " "), "Dataset": dataset_label.split(" ")[0]}
            for m, ml in zip(METRICS, METRIC_LABELS):
                row[ml] = scores[model_key][dataset_key].get(m, 0)
            rows.append(row)

    df = pd.DataFrame(rows)
    df["Row"] = df["Model"] + "\n" + df["Dataset"]
    df = df.set_index("Row")[METRIC_LABELS].astype(float)

    fig, ax = plt.subplots(figsize=(12, 6))
    sns.heatmap(df, annot=True, fmt=".3f", cmap="YlGnBu",
                linewidths=0.5, ax=ax, vmin=0, cbar_kws={"label": "Score"})
    ax.set_title("Model × Dataset × Metric Heatmap", fontsize=14, fontweight="bold", pad=14)
    ax.set_xlabel("")
    ax.set_ylabel("")
    plt.xticks(fontsize=10)
    plt.yticks(fontsize=9, rotation=0)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()
    print(f"Saved: {out_path}")


def main():
    if not os.path.exists(SCORES_FILE):
        print(f"Error: {SCORES_FILE} not found. Run run_eval.py first.")
        return

    scores = load_scores()
    plot_demo(scores,         "results/plots/demo.png")
    plot_bar(scores, "cnn_dailymail", "results/plots/cnn_dailymail.png")
    plot_bar(scores, "wmt",           "results/plots/wmt.png")
    plot_heatmap(scores,              "results/plots/heatmap.png")
    print("\nAll plots saved to results/plots/")


if __name__ == "__main__":
    main()
