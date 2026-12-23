"""训练与推理循环。只在公开验证集选择轮次，留出折最后才评估。"""
import math
import random
import json

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, TensorDataset

from utils.dataset import Images, CLASSES, fingerprint
from models.backbones import weights
from utils.metrics import evaluate


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def save_pt(obj, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".pt.tmp")
    torch.save(obj, temp)
    temp.replace(path)


def write_json(obj, path):
    temp = path.with_suffix(".json.tmp")
    temp.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")
    temp.replace(path)


@torch.no_grad()
def features(net, name, rows, cache_dir, device, batch_size):
    # 缓存仅依赖固定预训练模型、预处理及有序图像列表，未做任何依赖训练集的拟合。
    key = f"{name}-{weights(name)[1][:10]}-rgb224-v1-{fingerprint(rows)[:16]}.pt"
    path = cache_dir / key
    if path.is_file():
        print(f"读取特征 {path.name}")
        return torch.load(path, weights_only=True, map_location="cpu")
    net.eval().to(device)
    partial = path.with_suffix(".partial.pt")
    parts = []
    if partial.is_file():
        parts.append(torch.load(partial, weights_only=True, map_location="cpu"))
        print(f"{name} 已恢复 {len(parts[0])}/{len(rows)} 张图的特征")
    offset = len(parts[0]) if parts else 0
    loader = DataLoader(Images(rows[offset:]), batch_size=batch_size, shuffle=False)
    for i, (x, _) in enumerate(loader, 1):
        x = x.to(device)
        parts.append(torch.stack([net(x), net(x.flip(-1))], dim=1).cpu())
        if i % 20 == 0 and i < len(loader):
            save_pt(torch.cat(parts), partial)
        if i % 20 == 0 or i == len(loader):
            print(f"{name} 提取特征 {min(offset+i*batch_size,len(rows))}/{len(rows)}", flush=True)
    z = torch.cat(parts)
    if not torch.isfinite(z).all():
        raise ValueError("特征存在非有限值")
    save_pt(z, path)
    partial.unlink(missing_ok=True)
    return z


def frozen_data(z, rows, indices, augmented):
    x = z[indices]
    y = torch.tensor([rows[i].label for i in indices], dtype=torch.long)
    if augmented:
        return TensorDataset(x.flatten(0, 1), y.repeat_interleave(2))
    return TensorDataset(x[:, 0], y)


@torch.no_grad()
def solve_head(head, kind, train):
    x, y = train.tensors
    if kind == "knn":
        head.vectors.copy_(F.normalize(x, dim=1))
        head.labels.copy_(y)
    else:
        x = x.double()
        x0 = x.mean(0)
        centered = x - x0
        targets = F.one_hot(y, len(CLASSES)).double()
        gram = centered.T @ centered
        gram.diagonal().add_(0.3)
        w = torch.linalg.solve(gram, centered.T @ targets)
        head.weight.copy_(w.T)
        head.bias.copy_(targets.mean(0) - x0 @ w)


def rng_state(loader, use_cuda):
    key, values, pos, flag, cached = np.random.get_state()
    return {
        "python": random.getstate(),
        "numpy": (key, values.tolist(), pos, flag, cached),
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state() if use_cuda else None,
        "loader": loader.generator.get_state(),
    }


def restore_rng(state, loader):
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])
    if state["cuda"] is not None:
        torch.cuda.set_rng_state(state["cuda"])
    loader.generator.set_state(state["loader"])


def fit(net, head, active, train, val, config, device, folder, checkpoint_dir):
    device_type = torch.device(device).type
    net.to(device)
    head.to(device)
    kind = config["head"]
    direct = kind in ("ridge", "knn")
    if direct:
        solve_head(head, kind, train)
    else:
        groups = [{"params": head.parameters(), "lr": config["lr"]}]
        if active:
            groups.append({"params": [p for p in net.parameters() if p.requires_grad],
                           "lr": config["backbone_lr"]})
        opt = torch.optim.AdamW(groups, weight_decay=0.01)
        schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=config["epochs"])
        loss_fn = nn.MultiMarginLoss() if kind == "svm" else nn.CrossEntropyLoss()
        scaler = torch.amp.GradScaler("cuda", enabled=config["amp"])
        loader = DataLoader(train, batch_size=config["batch_size"], shuffle=True,
                            generator=torch.Generator().manual_seed(config["seed"]))

    resume = folder / "resume.pt"
    best_correct, history = -1, []
    if not direct and resume.is_file():
        saved = torch.load(resume, map_location="cpu", weights_only=True)
        checkpoint = saved["model"]
        if checkpoint["config"] != config or checkpoint["classes"] != list(CLASSES):
            raise ValueError(f"断点与当前配置不一致，请检查 {resume}")
        head.load_state_dict(checkpoint["head"])
        if "encoder" in checkpoint:
            net.load_state_dict(checkpoint["encoder"])
        opt.load_state_dict(saved["optimizer"])
        schedule.load_state_dict(saved["scheduler"])
        scaler.load_state_dict(saved["scaler"])
        history = saved["history"]
        best_row = max(history, key=lambda row: row["val"]["correct"])
        best_correct = best_row["val"]["correct"]
        # 若程序在提交断点后、写出最佳模型前退出，补齐这次写入。
        if best_row["epoch"] == checkpoint["epoch"]:
            save_pt(checkpoint, checkpoint_dir / "best.pt")
        write_json(history, folder / "history.json")
        restore_rng(saved["rng"], loader)
        del checkpoint, saved
        print(f"恢复断点，已完成 {len(history)}/{config['epochs']} 轮。", flush=True)

    for epoch in range(len(history) + 1, (1 if direct else config["epochs"]) + 1):
        train_loss = None
        if not direct:
            net.eval()
            for part in active:
                part.train()
            head.train()
            running = torch.zeros((), device=device)
            opt.zero_grad(set_to_none=True)
            # 按每个累积窗口的实际样本数缩放，包含最后的不完整窗口。
            window = config["batch_size"] * config["accum"]
            for i, (x, y) in enumerate(loader):
                x, y = x.to(device), y.to(device)
                n = min(window, len(train) - (i // config["accum"]) * window)
                with torch.autocast(device_type, enabled=config["amp"]):
                    loss = loss_fn(head(net(x)), y)
                scaler.scale(loss * (len(y) / n)).backward()
                running += loss.detach() * len(y)
                if (i + 1) % config["accum"] == 0 or i + 1 == len(loader):
                    scaler.step(opt)
                    scaler.update()
                    opt.zero_grad(set_to_none=True)
            schedule.step()
            train_loss = running.item() / len(train)
            if not math.isfinite(train_loss):
                raise ValueError("训练损失非有限，请检查学习率或关闭 AMP")

        stats, _ = evaluate(net, head, val, device, config["batch_size"])
        history.append({"epoch": epoch, "loss": train_loss, "val": stats})
        checkpoint = {"config": config, "classes": list(CLASSES), "epoch": epoch,
                      "head": head.state_dict(), "n_train_views": len(train)}
        if config["mode"] != "probe":
            checkpoint["encoder"] = net.state_dict()
        if not direct:
            # 先原子替换完整断点，再发布 best.pt 和日志。断电时保留上一次完整记录。
            save_pt({"model": checkpoint, "history": history, "optimizer": opt.state_dict(),
                     "scheduler": schedule.state_dict(), "scaler": scaler.state_dict(),
                     "rng": rng_state(loader, device_type == "cuda")}, resume)
        if stats["correct"] > best_correct:
            best_correct = stats["correct"]
            save_pt(checkpoint, checkpoint_dir / "best.pt")
        write_json(history, folder / "history.json")
        print(f"epoch {epoch:02d}  loss={train_loss if direct else round(train_loss, 5)}  "
              f"val={stats['correct']}/{stats['total']}", flush=True)

    best = torch.load(checkpoint_dir / "best.pt", weights_only=True, map_location="cpu")
    head.load_state_dict(best["head"])
    if "encoder" in best:
        net.load_state_dict(best["encoder"])
    return best["epoch"]
