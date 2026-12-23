"""对齐图像后逐样本投票，平局优先采用参与平局的 DINOv2。"""
from collections import Counter


def vote(predictions, preferred="dinov2_s14"):
    if not predictions:
        raise ValueError("No predictions")
    counts = Counter(predictions.values())
    top = max(counts.values())
    if preferred in predictions and counts[predictions[preferred]] == top:
        return predictions[preferred]
    return next(k for k, count in counts.items() if count == top)
