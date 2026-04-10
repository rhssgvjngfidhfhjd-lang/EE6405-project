"""
主评测脚本
用法：
  python evaluate.py             # 正式跑（SAMPLE_SIZE 条）
  python evaluate.py --quick     # 快速验证（5 条）
"""
import argparse
import json
import os
import sys

# 让子模块能 import config
sys.path.insert(0, os.path.dirname(__file__))

import config
from data.cnn_dailymail import load_cnn_dailymail
from data.wmt import load_wmt
from models import api_model, t5_model
from metrics.compute import compute_all


def run_model(model_key, model_cfg, inputs, task):
    print(f"\n>>> [{task}] Running {model_key} ...")
    if model_cfg["type"] == "api":
        preds = api_model.predict(model_key, model_cfg["id"], inputs, task)
    else:
        preds = t5_model.predict(inputs, task)
    return preds


def main(quick=False):
    sample_size = 5 if quick else config.SAMPLE_SIZE
    os.makedirs("results", exist_ok=True)

    print(f"Loading datasets (sample_size={sample_size})...")
    cnn_articles, cnn_refs = load_cnn_dailymail(sample_size)
    wmt_zh, wmt_en_refs = load_wmt(sample_size)

    task_data = {
        "cnn_dailymail": (cnn_articles, cnn_refs, "summarize"),
        "wmt":           (wmt_zh,      wmt_en_refs, "translate"),
    }

    scores = {}

    for model_key, model_cfg in config.MODELS.items():
        scores[model_key] = {}
        for dataset_name, (inputs, references, task) in task_data.items():
            preds = run_model(model_key, model_cfg, inputs, task)
            result = compute_all(preds, references)
            scores[model_key][dataset_name] = result
            print(f"  {model_key} / {dataset_name}: {result}")

    out_path = "results/scores.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(scores, f, indent=2, ensure_ascii=False)
    print(f"\nDone! Scores saved to {out_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true", help="只跑5条样本验证流程")
    args = parser.parse_args()
    main(quick=args.quick)
