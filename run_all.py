"""依次运行全部实验。中断后再次运行同一条命令即可续训。"""
import argparse
import contextlib
import os
import sys
import traceback
from datetime import datetime
from pathlib import Path

import torch

import train
from utils.dataset import ROOT, collect, default_root
from utils.engine import write_json


def plan(out, device, group="all"):
    seeds = ["--seeds", "2026", "2027", "2028"]
    cv = ["--folds", "5", *seeds]
    resnet = ["--models", "resnet18", "--batch-size", "8", "--accum", "4"]
    amp = ["--amp"] if device == "cuda" else []
    heads = ["mlp", "ridge", "svm", "knn"]
    if group == "heads":
        heads.insert(0, "linear")
    groups = [
        ("compare", "六个骨干网络（首个为 MobileNetV2 基线）", ["--models", "all"]),
        ("compare", "三组分层五折", ["--models", "all", *cv]),
        ("datasize", "训练数据规模", ["--models", "mobilenet_v2", "resnet50", "vit_b_16", "dinov2_s14",
                          "--fractions", "0.05", "0.1", "0.25", "0.5", "0.75", "1", *seeds]),
        # DINOv2 的 linear 已在第二组使用完全相同的划分和批大小跑过。
        ("heads", "DINOv2 分类头", ["--models", "dinov2_s14", "--heads", *heads, *cv]),
        ("finetune", "ResNet-18 冻结骨干", [*resnet, "--mode", "probe"]),
        ("finetune", "ResNet-18 随机初始化", [*resnet, "--mode", "scratch", *amp]),
        *[("finetune", f"ResNet-18 解冻末尾 {n} 个阶段",
           [*resnet, "--mode", "partial", "--depth", str(n), *amp]) for n in (1, 2, 3)],
        ("finetune", "ResNet-18 全量微调", [*resnet, "--mode", "full", *amp]),
    ]
    for key, title, flags in groups:
        if group not in ("all", key):
            continue
        args = train.arguments(["--out", str(out), "--device", device, *flags])
        count = len(args.models) * len(args.heads) * len(args.seeds) * args.folds * len(args.fractions)
        yield title, args, count


@contextlib.contextmanager
def exclusive(out):
    """进程退出时操作系统自动释放锁，避免两个总脚本同时写入同一目录。"""
    with (out / "run_all.lock").open("a+b") as lock:
        lock.seek(0)
        try:
            if os.name == "nt":
                import msvcrt
                msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            raise SystemExit("无法锁定输出目录，请检查是否已有总脚本正在运行。") from exc
        yield


class Tee:
    def __init__(self, log):
        self.log = log

    def write(self, message):
        self.log.write(message)
        self.log.flush()
        return sys.__stdout__.write(message)

    def flush(self):
        self.log.flush()
        sys.__stdout__.flush()


def execute(groups, data, out):
    total = sum(count for _, _, count in groups)
    status = dict(total=total, processed=0, skipped=0, completed=0, group="", run="")

    def update(state):
        status.update(state=state, timestamp=datetime.now().isoformat(timespec="seconds"))
        write_json(status, out / "progress.json")

    def progress(event, dest):
        status["run"] = str(dest.relative_to(out))
        if event == "running":
            print(f"\n[{status['processed'] + 1}/{total}] {status['group']}")
        else:
            status["processed"] += 1
            status[event] += 1
        update(event)

    try:
        update("starting")
        torch.set_num_threads(4)
        training, val = collect(data)
        print(f"数据目录 {data}，训练 {len(training)} 张，公开验证 {len(val)} 张")
        for title, args, count in groups:
            status["group"] = title
            args.data = data
            print(f"\n--- {title}，共 {count} 项 ---")
            for name in args.models:
                train.run_model(args, name, training, val, out / "metrics/runs", progress)
        if status["processed"] != total:
            raise RuntimeError("实验计数与计划不符")
        update("finished")
        print(f"全部 {total} 项已完成，本次新完成 {status['completed']} 项，跳过 {status['skipped']} 项。")
        return 0
    except KeyboardInterrupt:
        update("interrupted")
        print("\n已停止。再次执行相同命令将从最近的完整断点继续。")
        return 130
    except Exception:
        traceback.print_exc(file=sys.stdout)
        update("failed")
        print("执行失败。修复上方错误后，重新执行相同命令即可。")
        return 1


def main(group="all"):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--plan", action="store_true", help="只展示计划，不运行实验")
    p.add_argument("--out", type=Path, default=ROOT / "result")
    p.add_argument("--data", type=Path, default=default_root())
    p.add_argument("--device", choices=("cuda", "cpu"), default="cuda" if torch.cuda.is_available() else "cpu")
    cli = p.parse_args()
    out = cli.out.resolve()
    groups = list(plan(out, cli.device, group))
    print(f"设备 {cli.device}，共 {sum(n for _, _, n in groups)} 项，结果目录 {out}")
    if cli.plan:
        for title, _, count in groups:
            print(f"{count:3}  {title}")
        return 0
    out.mkdir(parents=True, exist_ok=True)
    with exclusive(out), (out / "run_all.log").open("a", encoding="utf-8") as log:
        with contextlib.redirect_stdout(Tee(log)):
            print(f"\n启动时间 {datetime.now():%Y-%m-%d %H:%M:%S}，设备 {cli.device}")
            return execute(groups, cli.data.resolve(), out)


if __name__ == "__main__":
    sys.exit(main())
