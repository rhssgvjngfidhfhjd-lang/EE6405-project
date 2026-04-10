import evaluate
import nltk

# 确保 METEOR 所需的 wordnet 已下载
nltk.download("wordnet", quiet=True)
nltk.download("omw-1.4", quiet=True)

_bleu = evaluate.load("sacrebleu")
_rouge = evaluate.load("rouge")
_meteor = evaluate.load("meteor")
_bertscore = evaluate.load("bertscore")


def compute_all(predictions, references):
    """
    predictions: List[str]
    references:  List[str]
    返回 dict，包含 bleu, rouge1, rouge2, rougeL, meteor, bertscore_f1（均为 0~1 浮点）
    """
    # sacrebleu 要求 references 为 List[List[str]]
    bleu_result = _bleu.compute(predictions=predictions, references=[[r] for r in references])
    rouge_result = _rouge.compute(predictions=predictions, references=references)
    meteor_result = _meteor.compute(predictions=predictions, references=references)
    bertscore_result = _bertscore.compute(predictions=predictions, references=references, lang="en")

    return {
        "bleu":         round(bleu_result["score"] / 100, 4),   # sacrebleu 返回 0~100，归一化
        "rouge1":       round(rouge_result["rouge1"], 4),
        "rouge2":       round(rouge_result["rouge2"], 4),
        "rougeL":       round(rouge_result["rougeL"], 4),
        "meteor":       round(meteor_result["meteor"], 4),
        "bertscore_f1": round(sum(bertscore_result["f1"]) / len(bertscore_result["f1"]), 4),
    }
