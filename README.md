# LLM-ChatBot

中文版本｜[English Version](README.en.md)

基于 Vue 3 的 LLM 聊天前端，附带针对摘要与翻译任务的模型评测基准（Benchmark）。

---

## 项目结构

```
LLM-ChatBot/
├── src/                        # 前端源码（Vue 3）
│   ├── components/
│   │   ├── ChatInput.vue       # 输入框（Enter 发送 / Shift+Enter 换行）
│   │   ├── ChatMessage.vue     # 消息气泡（Markdown 渲染 + 推理过程折叠）
│   │   ├── SideMenu.vue        # 侧边栏（对话列表 + 设置 + 语言切换 + 折叠）
│   │   └── SettingDialog.vue   # 设置弹窗（模型 / API Key / 参数）
│   ├── views/
│   │   └── ChatView.vue        # 主聊天页面
│   ├── stores/
│   │   ├── chat.js             # 对话状态（Pinia，localStorage 持久化）
│   │   ├── setting.js          # 设置状态（模型列表、参数）
│   │   └── language.js         # 语言状态（zh/en 切换）
│   ├── locale/
│   │   ├── index.js            # vue-i18n 实例配置
│   │   ├── zh.js               # 中文翻译
│   │   └── en.js               # 英文翻译
│   ├── router/
│   │   └── index.js            # Vue Router 配置
│   └── utils/
│       ├── api.js              # fetch 封装（流式 / 非流式）
│       ├── messageHandler.js   # SSE 流解析、消息格式化
│       └── markdown.js         # MarkdownIt 实例（代码高亮 / emoji / 链接）
├── benchmark/                  # 模型评测基准
│   ├── config.py               # 全局配置（模型、数据集、采样量）
│   ├── run_eval.py             # 主评测脚本
│   ├── plot.py                 # 综合可视化（demo.png）
│   ├── plot_extra.py           # 收敛曲线 + 带 CI 条形图
│   ├── data/
│   │   ├── cnn_dailymail.py    # CNN/DailyMail 数据加载
│   │   └── wmt.py              # WMT19 zh→en 数据加载
│   ├── models/
│   │   ├── api_model.py        # SiliconFlow API 模型（异步 + 断点续跑缓存）
│   │   └── t5_model.py         # 本地模型（T5-base / opus-mt-zh-en）
│   ├── metrics/
│   │   └── compute.py          # 指标计算（BLEU / ROUGE / METEOR / BERTScore）
│   └── results/
│       ├── scores.json         # 汇总评分
│       ├── predictions/        # 各模型逐条预测（.jsonl，兼作断点缓存）
│       └── plots/              # 输出图表
├── api.py                      # SiliconFlow API 测试脚本
├── index.html
├── package.json
└── vite.config.js
```

---

## 前端（Chat UI）

### 技术栈

| 层级 | 技术 |
|------|------|
| 框架 | Vue 3 + Vite |
| UI | Element Plus + @element-plus/icons-vue |
| 状态管理 | Pinia + pinia-plugin-persistedstate |
| 路由 | Vue Router 4 |
| 国际化 | vue-i18n (zh/en) |
| Markdown | markdown-it + highlight.js |
| HTTP | Fetch API（原生流式读取）+ Axios |

### 快速启动

```bash
npm install
npm run dev
```

### 主要功能

- **多对话管理**：侧边栏支持新建、切换、重命名、删除对话，数据持久化至 localStorage
- **流式响应**：SSE 逐 token 渲染，支持 `reasoning_content`（思维链）折叠展示
- **模型配置**：弹窗内可切换模型、填写 API Key、调节 temperature / top_p / top_k / max_tokens
- **Markdown 渲染**：代码块语法高亮、链接新标签打开、emoji 支持
- **国际化和折叠侧边栏**：支持中英文切换，侧边栏可折叠
- **API Key 持久化**：API Key 保存至 localStorage，下次打开自动填充

### 支持模型（SiliconFlow）

| 显示名 | 模型 ID |
|--------|---------|
| DeepSeek-R1 | `deepseek-ai/DeepSeek-R1-0528-Qwen3-8B` |
| Qwen3-8B | `Qwen/Qwen3-8B` |
| GLM-Z1-9B | `THUDM/GLM-Z1-9B-0414` |

> API Base URL：`https://api.siliconflow.cn/v1`（兼容 OpenAI 格式）

### 快捷键

| 操作 | 快捷键 |
|------|--------|
| 发送消息 | `Enter` |
| 换行 | `Shift + Enter` |

---

## Benchmark（模型评测）

### 评测设置

| 项目 | 内容 |
|------|------|
| 任务 | 新闻摘要（CNN/DailyMail）、中英翻译（WMT19 zh→en） |
| 模型 | Qwen3-8B · DeepSeek-R1-0528-Qwen3-8B · T5-base / opus-mt-zh-en |
| 样本量 | 100 条 |
| 指标 | BLEU · ROUGE-1/2/L · METEOR · BERTScore F1 |

### 安装依赖

```bash
pip install -r benchmark/requirements.txt
```

### 运行评测

```bash
cd benchmark

# 快速验证（5 条）
python3 run_eval.py --quick

# 正式评测（100 条，支持断点续跑）
python3 run_eval.py
```

### 生成图表

```bash
cd benchmark

# 综合图（table + 柱状图 + 雷达图） → results/plots/demo.png
python3 plot.py

# 收敛曲线 + 带 95% CI 的条形图
python3 plot_extra.py
```

### 评测结果（n=100）

**摘要任务（CNN/DailyMail）**

| 模型 | BLEU | ROUGE-1 | ROUGE-2 | ROUGE-L | METEOR | BERTScore F1 |
|------|------|---------|---------|---------|--------|--------------|
| Qwen3-8B | 0.0593 | 0.3388 | 0.1073 | 0.2144 | 0.3165 | 0.8727 |
| DeepSeek-R1 | 0.0588 | 0.3435 | 0.1044 | 0.2141 | 0.2888 | 0.8741 |
| T5-base | **0.1186** | **0.3856** | **0.1697** | **0.2713** | **0.3296** | 0.8730 |

**翻译任务（WMT19 zh→en）**

| 模型 | BLEU | ROUGE-1 | ROUGE-2 | ROUGE-L | METEOR | BERTScore F1 |
|------|------|---------|---------|---------|--------|--------------|
| Qwen3-8B | **0.2542** | **0.5988** | **0.3433** | **0.5158** | **0.5801** | **0.9426** |
| DeepSeek-R1 | 0.2422 | 0.5833 | 0.3259 | 0.5050 | 0.5580 | 0.9396 |
| T5-base | 0.1911 | 0.5449 | 0.2787 | 0.4715 | 0.5142 | 0.9304 |

### 主要发现

1. **摘要任务**：T5-base 在所有 n-gram 指标上领先，但三个模型的 BERTScore 几乎持平（0.873）。说明 LLM 生成的摘要语义质量相当，只是措辞更自由，与参考答案字面匹配度低。

2. **翻译任务**：LLM 全面优于专用翻译模型 opus-mt，Qwen3-8B 略优于 DeepSeek-R1，但两者差距在 95% CI 范围内不显著。

3. **收敛性**：摘要任务约 40 条样本后指标稳定，翻译任务约 30 条后稳定；BERTScore 在摘要任务上区分度极低（三模型差值 < 0.002），不适合作为该任务的主要评价指标。

### 断点续跑机制

预测结果实时写入 `results/predictions/<model>_<task>.jsonl`，中途中断后重新运行会自动跳过已完成的条目，无需从头开始。

---

## 输出图表一览

| 文件 | 内容 |
|------|------|
| `results/plots/demo.png` | 综合图：数值表 + 双任务柱状图 + 雷达图 |
| `results/plots/heatmap.png` | 模型 × 数据集 × 指标热力图 |
| `results/plots/convergence_*.png` | 各指标随样本量增加的收敛曲线 |
| `results/plots/bar_ci_*.png` | 带 95% 置信区间的模型对比条形图 |
| `results/plots/cnn_dailymail.png` / `wmt.png` | 任务专属综合图表 |

---

## 附录：API 测试脚本

项目根目录提供了 `api.py`，可用于快速验证 SiliconFlow API 连接：

```python
from openai import OpenAI

client = OpenAI(
    api_key="YOUR_API_KEY_HERE",
    base_url="https://api.siliconflow.cn/v1"
)

response = client.chat.completions.create(
    model="Qwen/Qwen3-8B",
    messages=[
        {"role": "system", "content": "你是一个有用的助手"},
        {"role": "user", "content": "你好，请介绍一下你自己"}
    ]
)
print(response.choices[0].message.content)
```

运行前请将 `YOUR_API_KEY_HERE` 替换为实际 API Key。
