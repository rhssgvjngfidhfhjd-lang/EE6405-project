import json
import os
import torch
from transformers import (
    AutoTokenizer, AutoModelForSeq2SeqLM,
    MarianTokenizer, MarianMTModel,
)
from tqdm import tqdm
from config import T5_BATCH_SIZE, T5_NUM_BEAMS

# summarize: T5-base（需要任务前缀）
# translate: Helsinki-NLP/opus-mt-zh-en（MarianMT，直接输入中文，无需前缀）
TASK_MODEL = {
    "summarize": "google-t5/t5-base",
    "translate":  "Helsinki-NLP/opus-mt-zh-en",
}

TASK_PREFIX = {
    "summarize": "summarize: ",
    "translate":  "",          # opus-mt 不需要前缀
}

MAX_INPUT = {
    "summarize": 512,
    "translate": 128,
}

MAX_OUTPUT = {
    "summarize": 150,
    "translate": 128,
}


def _cache_path(results_dir, task):
    os.makedirs(results_dir, exist_ok=True)
    return os.path.join(results_dir, f"t5-base_{task}.jsonl")


def _load_cache(cache_file):
    cached = {}
    if not os.path.exists(cache_file):
        return cached
    with open(cache_file, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                item = json.loads(line)
                cached[item["index"]] = item["prediction"]
    return cached


def predict(inputs, task, results_dir="results/predictions"):
    cache_file = _cache_path(results_dir, task)
    cached = _load_cache(cache_file)

    todo_indices = [i for i in range(len(inputs)) if i not in cached]

    if todo_indices:
        model_id = TASK_MODEL[task]
        device = "cuda" if torch.cuda.is_available() else "cpu"
        print(f"[t5-base/{task}] Loading {model_id} on {device}...")
        if task == "translate":
            tokenizer = MarianTokenizer.from_pretrained(model_id)
            model = MarianMTModel.from_pretrained(
                model_id,
                torch_dtype=torch.float16 if device == "cuda" else torch.float32,
            ).to(device)
        else:
            tokenizer = AutoTokenizer.from_pretrained(model_id)
            model = AutoModelForSeq2SeqLM.from_pretrained(
                model_id,
                torch_dtype=torch.float16 if device == "cuda" else torch.float32,
            ).to(device)
        model.eval()

        prefix = TASK_PREFIX[task]
        max_in = MAX_INPUT[task]
        max_out = MAX_OUTPUT[task]

        with open(cache_file, "a", encoding="utf-8") as f:
            for batch_start in tqdm(range(0, len(todo_indices), T5_BATCH_SIZE), desc=f"[t5-base/{task}]"):
                batch_indices = todo_indices[batch_start: batch_start + T5_BATCH_SIZE]
                batch_texts = [prefix + inputs[i] for i in batch_indices]

                enc = tokenizer(
                    batch_texts,
                    max_length=max_in,
                    truncation=True,
                    padding=True,
                    return_tensors="pt",
                ).to(device)

                with torch.no_grad():
                    out_ids = model.generate(
                        **enc,
                        max_new_tokens=max_out,
                        num_beams=T5_NUM_BEAMS,
                        early_stopping=True,
                    )

                preds = tokenizer.batch_decode(out_ids, skip_special_tokens=True)
                for idx, pred in zip(batch_indices, preds):
                    f.write(json.dumps({"index": idx, "prediction": pred}, ensure_ascii=False) + "\n")
                    cached[idx] = pred

    return [cached[i] for i in range(len(inputs))]
