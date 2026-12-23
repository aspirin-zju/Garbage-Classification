import torch
from torch.utils.data import DataLoader

@torch.no_grad()
def evaluate(net, head, data, device, batch_size):
    net.eval()
    head.eval()
    predictions, targets = [], []
    for x, y in DataLoader(data, batch_size=batch_size):
        scores = head(net(x.to(device)))
        if not torch.isfinite(scores).all():
            raise ValueError("预测分数存在非有限值，请检查学习率")
        predictions.extend(scores.argmax(1).tolist())
        targets.extend(y.tolist())
    correct = sum(a == b for a, b in zip(predictions, targets))
    return {"correct": correct, "total": len(data), "accuracy": correct / len(data)}, predictions


