import asyncio
import json
import os
import time
from openai import AsyncOpenAI
from tqdm.asyncio import tqdm_asyncio
from config import API_KEY, BASE_URL, API_CONCURRENCY

SUMMARIZE_PROMPT = (
    "Summarize the following news article in 2-3 concise sentences. "
    "Output only the summary, no extra explanation.\n\nArticle:\n{text}"
)

TRANSLATE_PROMPT = (
    "Translate the following Chinese text to English. "
    "Output only the translation, nothing else.\n\nChinese:\n{text}"
)


def _cache_path(results_dir, model_key, dataset_name):
    os.makedirs(results_dir, exist_ok=True)
    return os.path.join(results_dir, f"{model_key}_{dataset_name}.jsonl")


def _load_cache(cache_file):
    """返回已缓存的 {index: prediction} 字典"""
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


def _append_cache(cache_file, index, prediction):
    with open(cache_file, "a", encoding="utf-8") as f:
        f.write(json.dumps({"index": index, "prediction": prediction}, ensure_ascii=False) + "\n")


async def _call_with_retry(client, model_id, prompt, max_retries=3):
    for attempt in range(max_retries):
        try:
            response = await client.chat.completions.create(
                model=model_id,
                messages=[{"role": "user", "content": prompt}],
                max_tokens=256,
                temperature=0.0,
            )
            content = response.choices[0].message.content or ""
            # DeepSeek-R1 的 thinking 内容在 <think>...</think> 中，去掉
            if "<think>" in content:
                content = content.split("</think>")[-1].strip()
            return content.strip()
        except Exception as e:
            if attempt == max_retries - 1:
                return ""
            wait = 2 ** attempt
            await asyncio.sleep(wait)
    return ""


async def _run_async(model_id, prompts, cache_file):
    cached = _load_cache(cache_file)
    client = AsyncOpenAI(api_key=API_KEY, base_url=BASE_URL)
    sem = asyncio.Semaphore(API_CONCURRENCY)

    async def process(index, prompt):
        if index in cached:
            return index, cached[index]
        async with sem:
            result = await _call_with_retry(client, model_id, prompt)
            _append_cache(cache_file, index, result)
            return index, result

    tasks = [process(i, p) for i, p in enumerate(prompts)]
    results_map = {}
    for coro in tqdm_asyncio.as_completed(tasks, total=len(tasks)):
        idx, pred = await coro
        results_map[idx] = pred

    await client.close()
    return [results_map[i] for i in range(len(prompts))]


def predict(model_key, model_id, inputs, task, results_dir="results/predictions"):
    """
    task: "summarize" | "translate"
    返回 predictions 列表（与 inputs 等长）
    """
    cache_file = _cache_path(results_dir, model_key, task)

    if task == "summarize":
        prompts = [SUMMARIZE_PROMPT.format(text=t) for t in inputs]
    else:
        prompts = [TRANSLATE_PROMPT.format(text=t) for t in inputs]

    return asyncio.run(_run_async(model_id, prompts, cache_file))
