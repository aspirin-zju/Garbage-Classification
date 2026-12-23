"""从 best.pt 重新加载模型，按训练时保存的清单复测。"""
import argparse
import json
from pathlib import Path

import torch
from torch import nn
from utils.dataset import Images, collect, default_root, fingerprint
from utils.metrics import evaluate
from main import load_model, checkpoint_path


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=default_root())
    p.add_argument("--checkpoint", type=Path)
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--split", choices=["val", "held"], default="val")
    p.add_argument("--device", choices=["cuda", "cpu"], default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args()
    torch.set_num_threads(4)
    path = checkpoint_path(args.checkpoint, args.smoke)
    meta = path.parents[3] / "metrics/runs" / path.parent.parent.name / path.parent.name
    splits = json.loads((meta / "split.json").read_text(encoding="utf-8"))
    cfg = json.loads((meta / "config.json").read_text(encoding="utf-8"))
    names = splits[args.split]
    if not names:
        p.error("该运行没有独立留出折，请使用 --split val 或选择 --folds 5 的模型")
    train, val = collect(args.data)
    if cfg["smoke"]:
        print("当前复测的是快速测试权重，结果不用于论文。")
    elif fingerprint(train + val) != cfg["dataset_hash"]:
        raise ValueError("数据与训练时不一致，请检查 --data")
    lookup = {s.path.relative_to(args.data).as_posix(): s for s in train + val}
    dataset = Images([lookup[k] for k in names])
    model = load_model(path, args.device)
    stats, _ = evaluate(model, nn.Identity(), dataset, args.device, cfg["batch_size"])
    print(path)
    print(f"{args.split}: {stats['correct']}/{stats['total']} = {stats['accuracy']:.2%}")


if __name__ == "__main__":
    main()
