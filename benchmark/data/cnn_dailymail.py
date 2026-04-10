from datasets import load_dataset
from config import SAMPLE_SIZE


def load_cnn_dailymail(sample_size=SAMPLE_SIZE):
    """加载 CNN/DailyMail 测试集，返回 (articles, highlights) 列表"""
    dataset = load_dataset("cnn_dailymail", "3.0.0", split="test")
    dataset = dataset.shuffle(seed=42).select(range(sample_size))
    articles = [item["article"] for item in dataset]
    references = [item["highlights"] for item in dataset]
    return articles, references
