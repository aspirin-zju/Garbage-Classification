"""统一构建骨干网络。预训练参数和实验输出分开保存。"""
import hashlib
from functools import lru_cache

import torch
from torch import nn
from torchvision import models as tv

from utils.dataset import ROOT
from .dino import DinoSmall, dino_state

PRETRAINED = ROOT / "result/checkpoints/pretrained"
WEIGHTS = {
    "mobilenet_v2": "mobilenet_v2-7ebf99e0.pth",
    "resnet18": "resnet18-f37072fd.pth",
    "resnet50": "resnet50-11ad3fa6.pth",
    "efficientnet_b0": "efficientnet_b0_rwightman-7f5810bc.pth",
    "vit_b_16": "vit_b_16-c867db91.pth",
    "dinov2_s14": "dinov2-small.safetensors",
}
DINO_HASH = "ae1e99fcefd534ed978cdeb8326f08030c96e28b7a81ffcbc98a857c84d14be1"


@lru_cache(maxsize=None)
def weights(name):
    path = PRETRAINED / WEIGHTS[name]
    expected = DINO_HASH if name == "dinov2_s14" else path.stem.split("-")[-1]
    if not path.is_file():
        PRETRAINED.mkdir(exist_ok=True, parents=True)
        url = ("https://huggingface.co/facebook/dinov2-small/resolve/main/model.safetensors"
               if name == "dinov2_s14" else "https://download.pytorch.org/models/" + path.name)
        torch.hub.download_url_to_file(url, str(path), hash_prefix=expected)
    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    if not digest.startswith(expected):
        raise ValueError(f"权重校验失败，请检查 {path}")
    return path, digest


def encoder(name, pretrained=True):
    if name == "dinov2_s14":
        model = DinoSmall()
        if pretrained:
            model.load_state_dict(dino_state(weights(name)[0]))
        return model, 384
    model = getattr(tv, name)(weights=None)
    if pretrained:
        state = torch.load(weights(name)[0], map_location="cpu", weights_only=True)
        model.load_state_dict(state)
    if name.startswith("resnet"):
        dim = model.fc.in_features
        model.fc = nn.Identity()
    elif name == "vit_b_16":
        dim = model.hidden_dim
        model.heads = nn.Identity()
    else:
        dim = model.classifier[-1].in_features
        model.classifier = nn.Identity()
    return model, dim


def unfreeze(net, name, mode, depth):
    """返回独立切换到 train() 的模块，防止冻结层的 BN 统计被更新。"""
    net.eval().requires_grad_(False)
    if mode == "probe":
        return []
    if mode in ("full", "scratch"):
        return [net.requires_grad_(True)]
    if name.startswith("resnet"):
        stages = [net.layer1, net.layer2, net.layer3, net.layer4]
    elif name == "mobilenet_v2":
        # 依输出通道分组，最后一个阶段包含 320 通道块及末尾 1x1 卷积。
        stages = [net.features[i:j] for i, j in
                  [(1, 2), (2, 4), (4, 7), (7, 11), (11, 14), (14, 17), (17, 19)]]
    elif name == "efficientnet_b0":
        stages = list(net.features[1:-2]) + [net.features[-2:]]
    elif name == "vit_b_16":
        stages = list(net.encoder.layers)
    else:
        stages = list(net.blocks)
    if not 1 <= depth <= len(stages):
        raise ValueError(f"{name} 的 --depth 应在 1 到 {len(stages)} 之间")
    active = stages[-depth:]
    if name == "vit_b_16":
        active.append(net.encoder.ln)
    elif name == "dinov2_s14":
        active.append(net.norm)
    return [part.requires_grad_(True) for part in active]


