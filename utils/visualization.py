"""Rebuild both paper figures from frozen features and out-of-fold models."""
import argparse
import csv
import json
import shutil
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.nn import functional as F
from PIL import Image
from threadpoolctl import threadpool_limits

from utils.dataset import ROOT, CLASSES, PREPROCESS, collect, default_root
from utils.engine import features
from models.backbones import encoder
from models.heads import make_head

RESULT = ROOT / "result"
FIG = RESULT / "figures"
PAPER = ROOT / "paper/figures"
MET = RESULT / "metrics"
NAMES = ["mobilenet_v2", "resnet50", "vit_b_16", "dinov2_s14"]
# cA, cB, cC, cD and ink in the original document.
COLORS = {0:"#257DE0", 4:"#F47230", 8:"#00B894", 9:"#6A4CE2", 6:"#262A33"}
SAMPLES = ["train/00_00/00089.jpg", "train/00_05/00030.jpg", "train/03_02/00020.jpg"]


def table(name, fields, rows):
    with (MET / name).open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(fields.split())
        w.writerows(rows)


def distances(z, labels):
    # Uniform over unordered image pairs. Exclude self-pairs.
    i, j = np.triu_indices(len(z), k=1)
    d = (1 - z @ z.T)[i, j]
    same = labels[i] == labels[j]
    within, between = d[same].mean(), d[~same].mean()
    return [within, between, within/between]


def tsne(cache, device):
    from sklearn.manifold import TSNE
    from sklearn.decomposition import PCA
    train, val = collect(default_root())
    y = np.array([r.label for r in train])
    material = np.isin(y, list(COLORS))
    assert (len(train), material.sum()) == (2313, 448)
    stats, coords, ratios = [], [], []
    for name in NAMES:
        net, _ = encoder(name)
        feats = features(net, name, train+val, cache, device, 32)
        z = F.normalize(feats[:len(train), 0].double(), dim=1).numpy()
        del net, feats
        for group, ids in [("all", np.ones(len(y), bool)), ("material", material)]:
            row = distances(z[ids], y[ids])
            stats.append([name, group, int(ids.sum()), *row])
            if group == "all":
                ratios.append(row[-1])
            print(stats[-1], flush=True)
        low = PCA(n_components=50, svd_solver="randomized", random_state=42).fit_transform(z)
        xy = TSNE(n_components=2, perplexity=30, init="pca", learning_rate="auto",
                  max_iter=1000, random_state=42, n_jobs=1).fit_transform(low)
        assert np.isfinite(xy).all()
        coords.extend([name, r.path.relative_to(default_root()).as_posix(),
                       CLASSES[r.label], *point] for r, point in zip(train, xy))
        fig = plt.figure(figsize=(4.12/2.54, 3.7/2.54))
        ax = fig.add_axes([0, 0, 1, 1])
        ax.set_axis_off()
        ax.set_aspect("equal")
        ax.margins(.03)
        ax.scatter(*xy[~material].T, s=2.3, c="#CFD2D6", linewidths=0, alpha=.83)
        # Draw the five groups in shuffled order, without privileging one class.
        idx = np.random.default_rng(42).permutation(np.flatnonzero(material))
        ax.scatter(*xy[idx].T, s=5.2, c=[COLORS[int(y[i])] for i in idx],
                   alpha=.89, linewidths=.12, edgecolors="white")
        fig.savefig(FIG / f"tsne_{name}.pdf")
        plt.close(fig)
        shutil.copyfile(FIG / f"tsne_{name}.pdf", PAPER / f"tsne_{name}.pdf")
    table("tsne_distances.csv", "model group n within_cosine between_cosine ratio", stats)
    table("tsne_coordinates.csv", "model image label x y", coords)
    (PAPER / "ratios.tex").write_text("".join(
        "\\expandafter\\def\\csname ratio%d\\endcsname{%.3f}\n" % (i, r)
        for i, r in enumerate(ratios)), encoding="utf8")


def read(p):
    return json.loads(p.read_text(encoding="utf-8"))


def oof(name, image):
    for d in (MET / "runs" / name).glob("probe-linear-p1-s2026-f*of5-*"):
        for row in read(d / "held.json"):
            if row["image"] == image:
                assert image not in read(d / "split.json")["train"]
                state = torch.load(RESULT / "checkpoints" / name / d.name / "best.pt",
                                   map_location="cpu", weights_only=True)
                assert state["config"] == read(d / "config.json")
                return state, row
    raise ValueError(f"Missing out-of-fold model for {image}")


def grad_cam(net, name, head, x):
    acts = []
    layer = net.features if name == "mobilenet_v2" else net.layer4
    handle = layer.register_forward_hook(lambda m, inputs, out: acts.append(out))
    try:
        scores = head(net(x.requires_grad_(True)))
        k = int(scores.argmax())
        grad, = torch.autograd.grad(scores[0, k], acts[0])
        cam = (grad.mean((2, 3), keepdim=True) * acts[0]).sum(1).relu()
        return k, cam.detach()
    finally:
        handle.remove()


@torch.no_grad()
def rollout(net, name, head, x):
    """Mean across heads, add residual, row-normalize and compose in layer order."""
    mats, handles = [], []

    def capture(layer, args, output):
        if name == "vit_b_16":
            qkv = F.linear(args[0], layer.in_proj_weight, layer.in_proj_bias)
        else:
            qkv = output
        b, n, width = qkv.shape
        q, k, _ = qkv.reshape(b, n, 3, width//192, 64).permute(2,0,3,1,4)
        a = ((q @ k.transpose(-2,-1))/8).softmax(-1).mean(1)
        a = a + torch.eye(n, device=a.device)
        mats.append(a/a.sum(-1, keepdim=True))

    layers = ([b.self_attention for b in net.encoder.layers] if name == "vit_b_16"
              else [b.qkv for b in net.blocks])
    handles = [m.register_forward_hook(capture) for m in layers]
    try:
        k = int(head(net(x)).argmax())
    finally:
        for h in handles:
            h.remove()
    assert len(mats) == 12
    joint = mats[0]
    for m in mats[1:]:
        joint = m @ joint
    side = 14 if name == "vit_b_16" else 16
    return k, joint[:, 0, 1:].reshape(1, side, side)


def attention(device):
    records, grids = [], {}
    for col, name in enumerate(NAMES):
        net, dim = encoder(name)
        net.to(device).eval().requires_grad_(False)
        for i, path in enumerate(SAMPLES):
            state, truth = oof(name, path)
            head = make_head("linear", dim)
            head.load_state_dict(state["head"])
            head.to(device).eval()
            im = Image.open(default_root() / path).convert("RGB")
            x = PREPROCESS(im).unsqueeze(0).to(device)
            method = grad_cam if col < 2 else rollout
            pred, grid = method(net, name, head, x)
            assert CLASSES[pred] == truth["prediction"]
            assert torch.isfinite(grid).all() and grid.max() > grid.min()
            grids[f"{name}_{i}"] = grid.cpu().numpy()[0]
            a = F.interpolate(grid[:, None], (224,224), mode="bilinear",
                              align_corners=False)[0,0].cpu().numpy()
            a = (a-a.min())/(a.max()-a.min())
            heat = plt.get_cmap("inferno")(a)[...,:3]
            rgb = np.asarray(im.resize((224,224)), dtype=float)/255
            alpha = .26 + .52*a[...,None]
            blend = (1-alpha)*rgb + alpha*heat
            file = f"attention_{i}_{col}.png"
            Image.fromarray((255*blend).round().astype("uint8")).save(FIG/file)
            shutil.copyfile(FIG/file, PAPER/file)
            records.append([name, path, 2026, state['config']['fold'], truth["label"],
                            CLASSES[pred], method.__name__, grid.shape[-1], file])
            print(records[-1], flush=True)
    table("attention.csv", "model image seed fold label prediction method grid_side file", records)
    np.savez_compressed(FIG / "attention_values.npz", **grids)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--cache", type=Path, default=RESULT/"features")
    p.add_argument("--only", choices=["tsne","attention","both"], default="both")
    args = p.parse_args()
    torch.set_num_threads(4)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    for directory in (FIG, PAPER, MET):
        directory.mkdir(exist_ok=True, parents=True)
    if args.only != "tsne":
        attention(device)
    if args.only != "attention":
        with threadpool_limits(limits=2):
            tsne(args.cache, device)
