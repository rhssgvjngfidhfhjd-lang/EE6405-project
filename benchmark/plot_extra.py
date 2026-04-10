"""
额外图表：
  results/plots/convergence_cnn_dailymail.png  — 收敛曲线（摘要）
  results/plots/convergence_wmt.png            — 收敛曲线（翻译）
  results/plots/bar_ci_cnn_dailymail.png       — 带 95% CI 的条形图（摘要）
  results/plots/bar_ci_wmt.png                 — 带 95% CI 的条形图（翻译）
用法：cd benchmark && python3 plot_extra.py
"""
import json
import os
import sys
import numpy as np
import matplotlib
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats

sys.path.insert(0, os.path.dirname(__file__))

import config
from data.cnn_dailymail import load_cnn_dailymail
from data.wmt import load_wmt

import nltk
from nltk.translate.meteor_score import meteor_score as nltk_meteor
from nltk.tokenize import word_tokenize
from rouge_score import rouge_scorer as rs_lib
import sacrebleu as sb
from bert_score import score as bs_score

nltk.download("punkt",     quiet=True)
nltk.download("punkt_tab", quiet=True)
nltk.download("wordnet",   quiet=True)

matplotlib.rcParams["font.family"] = "DejaVu Sans"
os.makedirs("results/plots", exist_ok=True)

MODEL_LABELS = {
    "qwen3-8b":    "Qwen3-8B",
    "deepseek-r1": "DeepSeek-R1 0528",
    "t5-base":     "T5-base",
}
DATASET_LABELS = {
    "cnn_dailymail": "CNN/DailyMail (Summarization)",
    "wmt":           "WMT19 zh→en (Translation)",
}
METRICS       = ["bleu", "rouge1", "rouge2", "rougeL", "meteor", "bertscore_f1"]
METRIC_LABELS = ["BLEU", "ROUGE-1", "ROUGE-2", "ROUGE-L", "METEOR", "BERTScore"]
COLORS        = ["#4C72B0", "#DD8452", "#55A868"]


def load_predictions(model_key, task, n):
    path = f"results/predictions/{model_key}_{task}.jsonl"
    items = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                items.append(json.loads(line))
    items.sort(key=lambda x: x["index"])
    return [item["prediction"] for item in items[:n]]


def compute_per_sample(predictions, references):
    """返回每条样本的各指标分数（list of floats）"""
    # ROUGE
    scorer = rs_lib.RougeScorer(["rouge1", "rouge2", "rougeL"], use_stemmer=True)
    rouge1, rouge2, rougeL = [], [], []
    for p, r in zip(predictions, references):
        s = scorer.score(r, p)
        rouge1.append(s["rouge1"].fmeasure)
        rouge2.append(s["rouge2"].fmeasure)
        rougeL.append(s["rougeL"].fmeasure)

    # Sentence BLEU
    bleu = [sb.sentence_bleu(p, [r]).score / 100 for p, r in zip(predictions, references)]

    # METEOR（逐条）
    meteor = [nltk_meteor([word_tokenize(r)], word_tokenize(p))
              for p, r in zip(predictions, references)]

    # BERTScore（批量，只调一次）
    _, _, F1 = bs_score(predictions, references, lang="en", verbose=False)
    bertscore = F1.tolist()

    return {
        "bleu":         bleu,
        "rouge1":       rouge1,
        "rouge2":       rouge2,
        "rougeL":       rougeL,
        "meteor":       meteor,
        "bertscore_f1": bertscore,
    }


# ─── 收敛曲线 ─────────────────────────────────────────────────────────────────

def plot_convergence(all_per_sample, dataset_key, out_path):
    checkpoints = list(range(5, 101, 5))   # 5, 10, 15, ..., 100
    fig, axes = plt.subplots(2, 3, figsize=(16, 9))
    axes = axes.flatten()

    for i, (metric, mlabel) in enumerate(zip(METRICS, METRIC_LABELS)):
        ax = axes[i]
        for model_key, color in zip(MODEL_LABELS.keys(), COLORS):
            scores = all_per_sample[model_key][metric]
            running_means = [np.mean(scores[:k]) for k in checkpoints]
            ax.plot(checkpoints, running_means,
                    color=color, linewidth=2, marker="o", markersize=3,
                    label=MODEL_LABELS[model_key])

        ax.set_title(mlabel, fontsize=11, fontweight="bold")
        ax.set_xlabel("Sample size (n)", fontsize=9)
        ax.set_ylabel("Cumulative mean", fontsize=9)
        ax.grid(True, linestyle="--", alpha=0.4)
        ax.legend(fontsize=7)
        sns.despine(ax=ax)

    fig.suptitle(f"Convergence Curves — {DATASET_LABELS[dataset_key]}",
                 fontsize=14, fontweight="bold")
    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved: {out_path}")


# ─── 带 CI 的条形图 ────────────────────────────────────────────────────────────

def plot_bar_ci(all_per_sample, dataset_key, out_path):
    models = list(MODEL_LABELS.keys())
    x = np.arange(len(METRICS))
    width = 0.25

    fig, ax = plt.subplots(figsize=(14, 6))

    for i, (model_key, color) in enumerate(zip(models, COLORS)):
        means, cis = [], []
        for metric in METRICS:
            s = np.array(all_per_sample[model_key][metric])
            m  = np.mean(s)
            ci = stats.sem(s) * stats.t.ppf(0.975, df=len(s) - 1)
            means.append(m)
            cis.append(ci)

        bars = ax.bar(x + i * width, means, width,
                      label=MODEL_LABELS[model_key], color=color, alpha=0.85,
                      yerr=cis, capsize=4,
                      error_kw={"elinewidth": 1.5, "capthick": 1.5})

        for bar, m, ci in zip(bars, means, cis):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                m + ci + 0.008,
                f"{m:.3f}",
                ha="center", va="bottom", fontsize=7,
            )

    ax.set_xticks(x + width)
    ax.set_xticklabels(METRIC_LABELS, fontsize=10)
    ax.set_ylabel("Score", fontsize=11)
    ax.set_ylim(0, min(1.0, ax.get_ylim()[1] * 1.2))
    ax.set_title(f"Model Comparison with 95% CI — {DATASET_LABELS[dataset_key]}",
                 fontsize=13, fontweight="bold", pad=12)
    ax.legend(fontsize=9)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    sns.despine(ax=ax)

    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved: {out_path}")


# ─── main ─────────────────────────────────────────────────────────────────────

def main():
    n = config.SAMPLE_SIZE   # 100

    print("Loading datasets...")
    _, cnn_refs = load_cnn_dailymail(n)
    _, wmt_refs = load_wmt(n)

    task_map = {
        "cnn_dailymail": ("summarize", cnn_refs),
        "wmt":           ("translate", wmt_refs),
    }

    for dataset_key, (task, refs) in task_map.items():
        print(f"\n=== {DATASET_LABELS[dataset_key]} ===")
        all_per_sample = {}
        for model_key in MODEL_LABELS.keys():
            print(f"  [{model_key}] computing per-sample scores...")
            preds = load_predictions(model_key, task, n)
            all_per_sample[model_key] = compute_per_sample(preds, refs)

        plot_convergence(all_per_sample, dataset_key,
                         f"results/plots/convergence_{dataset_key}.png")
        plot_bar_ci(all_per_sample, dataset_key,
                    f"results/plots/bar_ci_{dataset_key}.png")

    print("\nAll done!")


if __name__ == "__main__":
    main()
