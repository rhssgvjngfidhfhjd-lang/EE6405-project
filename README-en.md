# LLM-ChatBot

[中文版本](README.md)｜English Version

A Vue 3-based LLM chat frontend with a model evaluation benchmark (Benchmark) for summarization and translation tasks.

---

## Project Structure

```
LLM-ChatBot/
├── src/                        # Frontend source code (Vue 3)
│   ├── components/
│   │   ├── ChatInput.vue       # Input box (Enter to send / Shift+Enter for new line)
│   │   ├── ChatMessage.vue     # Message bubble (Markdown rendering + reasoning process collapse)
│   │   ├── SideMenu.vue        # Sidebar (conversation list + settings + language switch + collapse)
│   │   └── SettingDialog.vue   # Settings dialog (model / API Key / parameters)
│   ├── views/
│   │   └── ChatView.vue        # Main chat page
│   ├── stores/
│   │   ├── chat.js             # Chat state (Pinia, localStorage persistence)
│   │   ├── setting.js          # Settings state (model list, parameters)
│   │   └── language.js         # Language state (zh/en switch)
│   ├── locale/
│   │   ├── index.js            # vue-i18n instance configuration
│   │   ├── zh.js               # Chinese translations
│   │   └── en.js               # English translations
│   ├── router/
│   │   └── index.js            # Vue Router configuration
│   └── utils/
│       ├── api.js              # fetch wrapper (streaming / non-streaming)
│       ├── messageHandler.js   # SSE stream parsing, message formatting
│       └── markdown.js         # MarkdownIt instance (code highlighting / emoji / links)
├── benchmark/                  # Model evaluation benchmark
│   ├── config.py               # Global configuration (models, datasets, sample size)
│   ├── run_eval.py             # Main evaluation script
│   ├── plot.py                 # Comprehensive visualization (demo.png)
│   ├── plot_extra.py           # Convergence curves + bar charts with CI
│   ├── data/
│   │   ├── cnn_dailymail.py    # CNN/DailyMail data loader
│   │   └── wmt.py              # WMT19 zh→en data loader
│   ├── models/
│   │   ├── api_model.py        # SiliconFlow API model (async + resume cache)
│   │   └── t5_model.py         # Local model (T5-base / opus-mt-zh-en)
│   ├── metrics/
│   │   └── compute.py          # Metrics computation (BLEU / ROUGE / METEOR / BERTScore)
│   └── results/
│       ├── scores.json         # Aggregated scores
│       ├── predictions/        # Per-model predictions (.jsonl, also used as resume cache)
│       └── plots/              # Output charts
├── api.py                      # SiliconFlow API test script
├── index.html
├── package.json
└── vite.config.js
```

---

## Frontend (Chat UI)

### Tech Stack

| Layer | Technology |
|-------|------------|
| Framework | Vue 3 + Vite |
| UI | Element Plus + @element-plus/icons-vue |
| State Management | Pinia + pinia-plugin-persistedstate |
| Routing | Vue Router 4 |
| Internationalization | vue-i18n (zh/en) |
| Markdown | markdown-it + highlight.js |
| HTTP | Fetch API (native streaming) + Axios |

### Quick Start

```bash
npm install
npm run dev
```

### Main Features

- **Multi-conversation management**: Sidebar supports creating, switching, renaming, and deleting conversations with data persisted to localStorage
- **Streaming response**: SSE token-by-token rendering with collapsible `reasoning_content` (chain of thought) display
- **Model configuration**: Dialog allows switching models, entering API Key, adjusting temperature / top_p / top_k / max_tokens
- **Markdown rendering**: Code block syntax highlighting, links open in new tab, emoji support
- **Internationalization and collapsible sidebar**: Supports Chinese/English switching, sidebar can collapse
- **API Key persistence**: API Key saved to localStorage, auto-fills on next open

### Supported Models (SiliconFlow)

| Display Name | Model ID |
|--------------|----------|
| DeepSeek-R1 | `deepseek-ai/DeepSeek-R1-0528-Qwen3-8B` |
| Qwen3-8B | `Qwen/Qwen3-8B` |
| GLM-Z1-9B | `THUDM/GLM-Z1-9B-0414` |

> API Base URL: `https://api.siliconflow.cn/v1` (OpenAI-compatible)

### Keyboard Shortcuts

| Action | Shortcut |
|--------|----------|
| Send message | `Enter` |
| New line | `Shift + Enter` |

---

## Benchmark (Model Evaluation)

### Evaluation Settings

| Item | Content |
|------|---------|
| Tasks | News summarization (CNN/DailyMail), Chinese-English translation (WMT19 zh→en) |
| Models | Qwen3-8B · DeepSeek-R1-0528-Qwen3-8B · T5-base / opus-mt-zh-en |
| Sample Size | 100 |
| Metrics | BLEU · ROUGE-1/2/L · METEOR · BERTScore F1 |

### Install Dependencies

```bash
pip install -r benchmark/requirements.txt
```

### Run Evaluation

```bash
cd benchmark

# Quick validation (5 samples)
python3 run_eval.py --quick

# Full evaluation (100 samples, supports resume)
python3 run_eval.py
```

### Generate Charts

```bash
cd benchmark

# Comprehensive chart (table + dual-task bar chart + radar chart) → results/plots/demo.png
python3 plot.py

# Convergence curves + bar charts with 95% CI
python3 plot_extra.py
```

### Evaluation Results (n=100)

**Summarization Task (CNN/DailyMail)**

| Model | BLEU | ROUGE-1 | ROUGE-2 | ROUGE-L | METEOR | BERTScore F1 |
|-------|------|---------|---------|---------|--------|--------------|
| Qwen3-8B | 0.0593 | 0.3388 | 0.1073 | 0.2144 | 0.3165 | 0.8727 |
| DeepSeek-R1 | 0.0588 | 0.3435 | 0.1044 | 0.2141 | 0.2888 | 0.8741 |
| T5-base | **0.1186** | **0.3856** | **0.1697** | **0.2713** | **0.3296** | 0.8730 |

**Translation Task (WMT19 zh→en)**

| Model | BLEU | ROUGE-1 | ROUGE-2 | ROUGE-L | METEOR | BERTScore F1 |
|-------|------|---------|---------|---------|--------|--------------|
| Qwen3-8B | **0.2542** | **0.5988** | **0.3433** | **0.5158** | **0.5801** | **0.9426** |
| DeepSeek-R1 | 0.2422 | 0.5833 | 0.3259 | 0.5050 | 0.5580 | 0.9396 |
| T5-base | 0.1911 | 0.5449 | 0.2787 | 0.4715 | 0.5142 | 0.9304 |

### Key Findings

1. **Summarization task**: T5-base leads on all n-gram metrics, but the three models have nearly identical BERTScore (~0.873). This indicates that LLM-generated summaries have comparable semantic quality but use more flexible phrasing with lower literal match to reference.

2. **Translation task**: LLMs comprehensively outperform the specialized translation model opus-mt. Qwen3-8B slightly outperforms DeepSeek-R1, but the difference is not significant within the 95% CI range.

3. **Convergence**: Metrics stabilize after ~40 samples for summarization and ~30 samples for translation. BERTScore has extremely low discriminability on summarization (model difference < 0.002) and is not suitable as a primary evaluation metric for this task.

### Resume Mechanism

Predictions are written in real-time to `results/predictions/<model>_<task>.jsonl`. If interrupted, restarting will automatically skip completed entries without starting over.

---

## Output Charts Overview

| File | Content |
|------|---------|
| `results/plots/demo.png` | Comprehensive chart: table + dual-task bar chart + radar chart |
| `results/plots/heatmap.png` | Model × dataset × metric heatmap |
| `results/plots/convergence_*.png` | Convergence curves for each metric as sample size increases |
| `results/plots/bar_ci_*.png` | Model comparison bar charts with 95% confidence intervals |
| `results/plots/cnn_dailymail.png` / `wmt.png` | Task-specific comprehensive charts |

---

## Appendix: API Test Script

The project root provides `api.py` for quickly testing SiliconFlow API connectivity:

```python
from openai import OpenAI

client = OpenAI(
    api_key="YOUR_API_KEY_HERE",
    base_url="https://api.siliconflow.cn/v1"
)

response = client.chat.completions.create(
    model="Qwen/Qwen3-8B",
    messages=[
        {"role": "system", "content": "You are a helpful assistant."},
        {"role": "user", "content": "Hello, please introduce yourself."}
    ]
)
print(response.choices[0].message.content)
```

Replace `YOUR_API_KEY_HERE` with your actual API key before running.
