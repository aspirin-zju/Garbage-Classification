"""本地训练。默认运行 MobileNetV2 线性探测。"""
import argparse
import hashlib
import itertools
import json
from pathlib import Path

import torch
from torch import nn

from utils.dataset import ROOT, CLASSES, Images, collect, default_root, fingerprint, split_indices
from utils.engine import evaluate, features, fit, frozen_data, seed_all, write_json
from models.heads import make_head
from models.backbones import WEIGHTS, encoder, unfreeze, weights


def arguments(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=default_root())
    p.add_argument("--out", type=Path, default=ROOT / "result")
    p.add_argument("--models", nargs="+", choices=[*WEIGHTS, "all"], default=["mobilenet_v2"])
    p.add_argument("--mode", choices=["probe", "partial", "full", "scratch"], default="probe")
    p.add_argument("--depth", type=int, default=1, help="partial 模式下解冻的末尾阶段数")
    p.add_argument("--heads", nargs="+", choices=["linear", "mlp", "ridge", "svm", "knn"],
                   default=["linear"])
    p.add_argument("--fractions", type=float, nargs="+", default=[1.0])
    p.add_argument("--seeds", type=int, nargs="+", default=[42])
    p.add_argument("--folds", type=int, default=1, help="1 表示使用全部训练数据，5 表示逐折训练")
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--lr", type=float, default=0.002)
    p.add_argument("--backbone-lr", type=float, help="默认为微调 0.0001，随机初始化时与分类头一致")
    p.add_argument("--accum", type=int, default=1)
    p.add_argument("--amp", action="store_true", help="CUDA 下微调时使用混合精度")
    p.add_argument("--device", choices=["cpu", "cuda"], default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--smoke", action="store_true", help="每类最多训练两张，验证一张，只跑一轮")
    p.add_argument("--force", action="store_true", help="重新运行已经完成的相同配置")
    p.add_argument("--config", type=Path, help="YAML 模型配置，命令行显式选项优先")
    opt, _ = p.parse_known_args(argv)
    if opt.config:
        import yaml
        config = yaml.safe_load(opt.config.read_text(encoding="utf-8"))
        if not isinstance(config, dict):
            p.error("配置文件须为键值映射")
        flags = []
        for key, value in config.items():
            if key not in {"models","mode","heads","depth","seeds","fractions","folds","epochs","batch_size","lr","backbone_lr","accum"}:
                p.error(f"未知配置项 {key}")
            flags.append("--" + key.replace("_", "-"))
            flags.extend(map(str, value if isinstance(value, list) else [value]))
        import sys
        argv = flags + list(sys.argv[1:] if argv is None else argv)
    a = p.parse_args(argv)
    if "all" in a.models:
        a.models = list(WEIGHTS)
    if a.mode != "probe" and any(h not in ("linear", "mlp") for h in a.heads):
        p.error("微调和从头训练只支持 linear 或 mlp")
    if a.amp and (a.mode == "probe" or a.device != "cuda"):
        p.error("--amp 仅适用于 CUDA 上的 partial、full、scratch")
    if a.mode != "partial" and a.depth != 1:
        p.error("--depth 仅用于 partial")
    if min(a.folds, a.epochs, a.batch_size, a.accum, a.depth, a.lr) <= 0:
        p.error("折数、轮数、批大小、累积步数、深度和学习率均须为正")
    if min(a.seeds) < 0 or max(a.seeds) >= 2**32 or not all(0 < f <= 1 for f in a.fractions):
        p.error("种子范围为 [0, 2**32)，训练比例范围为 (0, 1]")
    if a.backbone_lr is None:
        a.backbone_lr = a.lr if a.mode == "scratch" else 1e-4
    if a.backbone_lr <= 0:
        p.error("--backbone-lr 必须大于零")
    if a.smoke:
        a.epochs = 1
        a.fractions = [1.0]
    return a


def run_model(a, name, train, val, base, progress=None):
    rows = train + val
    data_hash = fingerprint(rows)
    cached = None
    source = None if a.mode == "scratch" else weights(name)[1]
    jobs = itertools.product(a.seeds, range(a.folds), a.fractions, a.heads)
    for seed, fold, fraction, head_name in jobs:
        fit_ids, held_ids = split_indices(train, seed, a.folds, fold, fraction, a.smoke)
        val_ids = list(range(len(train), len(rows)))
        cfg = dict(model=name, mode=a.mode, depth=a.depth, head=head_name,
                   fraction=fraction, seed=seed, folds=a.folds, fold=fold + 1,
                   epochs=a.epochs, batch_size=a.batch_size, accum=a.accum,
                   lr=a.lr, backbone_lr=a.backbone_lr, amp=a.amp, smoke=a.smoke,
                   dataset_hash=data_hash, weights_hash=source, device=a.device)
        tag = hashlib.sha256(json.dumps(cfg, sort_keys=True).encode()).hexdigest()[:10]
        mode = f"partial{a.depth}" if a.mode == "partial" else a.mode
        dest = base / name / f"{mode}-{head_name}-p{fraction:g}-s{seed}-f{fold+1}of{a.folds}-{tag}"
        checkpoint_dir = a.out / "checkpoints" / dest.relative_to(base)
        checkpoint_dir.mkdir(parents=True, exist_ok=True)
        latest = a.out / "checkpoints/latest.txt"
        if progress:
            progress("running", dest)
        print(f"\n{dest}  train={len(fit_ids)} val={len(val_ids)} held={len(held_ids)}", flush=True)
        required = ["done.json", "config.json", "split.json", "history.json", "val.json"]
        if held_ids:
            required.append("held.json")
        if not a.force and (checkpoint_dir / "best.pt").is_file() and all((dest / f).is_file() for f in required):
            print("已有完整记录，跳过。")
            (dest / "resume.pt").unlink(missing_ok=True)
            latest.write_text((dest.relative_to(base) / "best.pt").as_posix(), encoding="utf-8")
            if progress:
                progress("skipped", dest)
            continue
        dest.mkdir(parents=True, exist_ok=True)
        (dest / "done.json").unlink(missing_ok=True)
        if a.force:
            (dest / "resume.pt").unlink(missing_ok=True)
        write_json(cfg, dest / "config.json")
        splits = {"train": fit_ids, "val": val_ids, "held": held_ids}
        write_json({part: [rows[i].path.relative_to(a.data).as_posix() for i in ids]
                    for part, ids in splits.items()}, dest / "split.json")

        seed_all(seed)
        if a.mode == "probe":
            if cached is None:
                net, dim = encoder(name)
                cached = features(net, name, rows, a.out / "features", a.device, a.batch_size)
                del net
            dim = cached.shape[-1]
            net, active = nn.Identity(), []
            sets = {part: frozen_data(cached, rows, ids, part == "train")
                    for part, ids in splits.items() if ids}
        else:
            net, dim = encoder(name, pretrained=a.mode != "scratch")
            active = unfreeze(net, name, a.mode, a.depth)
            sets = {part: Images([rows[i] for i in ids], augmented=part == "train")
                    for part, ids in splits.items() if ids}

        # 随机初始化不受是否命中缓存、之前跑了多少个模型影响。
        seed_all(seed)
        head = make_head(head_name, dim, len(sets["train"]))
        best = fit(net, head, active, sets["train"], sets["val"], cfg, a.device, dest, checkpoint_dir)
        summary = {"best_epoch": best}
        for part in ("val", "held"):
            if part not in sets:
                continue
            stats, preds = evaluate(net, head, sets[part], a.device, a.batch_size)
            summary[part] = stats
            write_json([{"image": rows[i].path.relative_to(a.data).as_posix(),
                         "label": CLASSES[rows[i].label], "prediction": CLASSES[pred]}
                        for i, pred in zip(splits[part], preds)], dest / f"{part}.json")
        write_json(summary, dest / "done.json")
        (dest / "resume.pt").unlink(missing_ok=True)
        latest.write_text((dest.relative_to(base) / "best.pt").as_posix(), encoding="utf-8")
        print("已保存", checkpoint_dir / "best.pt", flush=True)
        if progress:
            progress("completed", dest)
        del net, head, active, sets


def main():
    a = arguments()
    torch.set_num_threads(4)
    train, val = collect(a.data)
    print(f"device={a.device}  data={a.data}  train={len(train)}  val={len(val)}")
    if a.smoke:
        # 仅截取少量样本。快速测试的缓存、权重与正式训练分离。
        train = [s for y in range(len(CLASSES))
                 for s in [row for row in train if row.label == y][:max(2, a.folds + 1)]]
        val = [next(row for row in val if row.label == y) for y in range(len(CLASSES))]
        a.out = a.out / "smoke"
        print("快速测试，只检查程序流程。")
    for name in a.models:
        run_model(a, name, train, val, a.out / "metrics/runs")


if __name__ == "__main__":
    main()
