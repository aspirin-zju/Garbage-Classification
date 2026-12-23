"""本地推理。默认使用上一次正式训练完成的模型。"""
import argparse
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
from torch import nn
from PIL import Image

from utils.dataset import ROOT, CLASSES, PREPROCESS
from models.heads import make_head
from models.backbones import encoder, weights


def checkpoint_path(path=None, smoke=False):
    if path is not None:
        return Path(path).resolve()
    folder = ROOT / "result" / ("smoke/checkpoints" if smoke else "checkpoints")
    latest = folder / "latest.txt"
    if not latest.is_file():
        raise FileNotFoundError("请先运行 train.py，或使用 --checkpoint 指定 best.pt")
    return folder / latest.read_text(encoding="utf-8").strip()


def load_model(path, device="cpu"):
    state = torch.load(path, map_location="cpu", weights_only=True)
    cfg = state["config"]
    if state["classes"] != list(CLASSES):
        raise ValueError("模型的类别顺序与当前数据集不同")
    probe = cfg["mode"] == "probe"
    if probe and weights(cfg["model"])[1] != cfg["weights_hash"]:
        raise ValueError("骨干网络权重已改变，请使用与训练时一致的预训练文件")
    net, dim = encoder(cfg["model"], pretrained=probe)
    if not probe:
        net.load_state_dict(state["encoder"])
    head = make_head(cfg["head"], dim, state["n_train_views"])
    head.load_state_dict(state["head"])
    return nn.Sequential(net, head).to(device).eval()


@lru_cache(maxsize=1)
def _cached(path, modified):
    return load_model(path)


@torch.no_grad()
def predict(image):
    """输入 RGB 数组、PIL 对象或本地路径，返回 26 个英文类名之一。"""
    path = checkpoint_path()
    model = _cached(path, path.stat().st_mtime_ns)
    return infer(model, image)


@torch.no_grad()
def infer(model, image):
    if isinstance(image, (str, Path)):
        with Image.open(image) as im:
            image = im.convert("RGB")
    elif not isinstance(image, Image.Image):
        arr = np.asarray(image)
        if arr.dtype.kind == "f" and arr.max() <= 1:
            arr = arr * 255
        image = Image.fromarray(np.uint8(np.clip(arr, 0, 255)))
    x = PREPROCESS(image.convert("RGB")).unsqueeze(0)
    return CLASSES[model(x.to(next(model.parameters()).device)).argmax(1).item()]


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("image", type=Path)
    p.add_argument("--checkpoint", type=Path)
    p.add_argument("--smoke", action="store_true")
    args = p.parse_args()
    torch.set_num_threads(4)
    print(infer(load_model(checkpoint_path(args.checkpoint, args.smoke)), args.image))
