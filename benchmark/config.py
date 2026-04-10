API_KEY = "YOUR_API_KEY_HERE"
BASE_URL = "https://api.siliconflow.cn/v1"

MODELS = {
    "qwen3-8b": {
        "type": "api",
        "id": "Qwen/Qwen3-8B",
    },
    "deepseek-r1": {
        "type": "api",
        "id": "deepseek-ai/DeepSeek-R1-0528-Qwen3-8B",
    },
    "t5-base": {
        "type": "local",
        # summarize 任务用 T5-base，translate 任务用 opus-mt-zh-en
        "id": {
            "summarize": "google-t5/t5-base",
            "translate":  "Helsinki-NLP/opus-mt-zh-en",
        },
    },
}

DATASETS = ["cnn_dailymail", "wmt"]

SAMPLE_SIZE = 100

# API 并发数（防止触发限流）
API_CONCURRENCY = 5

# T5 推理参数
T5_BATCH_SIZE = 16
T5_NUM_BEAMS = 4
