from datasets import load_dataset
from config import SAMPLE_SIZE


def load_wmt(sample_size=SAMPLE_SIZE):
    """加载 WMT19 zh-en 测试集，返回 (zh_texts, en_references) 列表"""
    dataset = load_dataset("wmt19", "zh-en", split="validation")
    dataset = dataset.shuffle(seed=42).select(range(sample_size))
    zh_texts = [item["translation"]["zh"] for item in dataset]
    en_references = [item["translation"]["en"] for item in dataset]
    return zh_texts, en_references
