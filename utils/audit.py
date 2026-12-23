"""报告补充分析：逐类错误、配对检验、末轮口径、近重复敏感性，并核对曲线数据。
用法: python -m utils.audit    依赖: numpy, Pillow"""
import collections as C, json, math, statistics as st
from pathlib import Path
import numpy as np
from PIL import Image

from models.ensemble import vote
from utils.dataset import CLASSES, CODES
from itertools import combinations
KIT = Path(__file__).resolve().parents[1]
OUT = KIT / "paper"
DATA = KIT / "datasets/garbage_26x100"
MODELS = ["mobilenet_v2", "resnet18", "resnet50", "efficientnet_b0", "vit_b_16", "dinov2_s14"]
SEEDS = (2026, 2027, 2028)
load = lambda p: json.loads(Path(p).read_text(encoding="utf-8"))
RUNS = [(p.parent, load(p)) for p in sorted(KIT.glob("result/metrics/runs/*/*/config.json"))]


def check_curve(file, expected):
    assert file.read_text(encoding="utf8") == expected, file


def pick(**kw):
    return [d for d, c in RUNS if c["head"] == "linear" and all(c[k] == v for k, v in kw.items())]


def sign_test(b, c):
    """McNemar 精确检验（双侧）。"""
    n, k = b + c, min(b, c)
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)


def main():
    oof, fold = {}, {}
    for m in MODELS:
        for s in SEEDS:
            for d in pick(model=m, folds=5, seed=s):
                fold_id = load(d / "config.json")["fold"]
                for r in load(d / "held.json"):
                    oof.setdefault((m, s), {})[r["image"]] = (r["label"], r["prediction"])
                    fold[s, r["image"]] = fold_id
            assert len(oof[m, s]) == 2313

    print("== 折外准确率")
    for m in MODELS:
        k = [sum(l == p for l, p in oof[m, s].values()) for s in SEEDS]
        print(m, k, f"{st.mean(k)/23.13:.2f} ± {st.stdev(k)/23.13:.2f}")

    print("== MobileNetV2 vs DINOv2 配对")
    A, B = "mobilenet_v2", "dinov2_s14"
    for s in SEEDS:
        a = {i: l == p for i, (l, p) in oof[A, s].items()}
        b = {i: l == p for i, (l, p) in oof[B, s].items()}
        f, n = sum(b[i] and not a[i] for i in a), sum(a[i] and not b[i] for i in a)
        print(s, "纠错", f, "新增", n, f"p={sign_test(f, n):.1e}")

    print("== 逐类错误数（三个种子合计）")
    HARD = {"Plastic Bottle", "Glassware", "Paper", "Metalware", "Cardboard"}
    err = {m: C.Counter(l for s in SEEDS for l, p in oof[m, s].values() if l != p) for m in (A, B)}
    for l, k in err[A].most_common():
        print(f"{l:24s}{k:4d}{err[B][l]:4d}")
    for m in (A, B):
        e = [(l, p) for s in SEEDS for l, p in oof[m, s].values() if l != p]
        n = sum(l in HARD for s in SEEDS for l, p in oof[m, s].values())
        h = sum(l in HARD for l, p in e)
        print(m, f"五个材质类错误 {h}/{len(e)}，错误率 {h/n:.2%}；其余类 {(len(e)-h)/(6939-n):.2%}；"
              f"五类内部互混 {sum(l in HARD and p in HARD for l, p in e)}",
              "无序类别对", C.Counter(tuple(sorted(x)) for x in e).most_common(5))

    print("== 公开验证：最佳轮与末轮口径（%）")
    for m in (A, "resnet50", "vit_b_16", B):
        for f in (0.05, 0.1, 0.25, 0.5, 0.75, 1.0):
            h = [load(d / "history.json") for s in SEEDS for d in pick(model=m, folds=1, seed=s, fraction=f)]
            print(m, f, f"best {st.mean(max(r['val']['correct'] for r in x) for x in h)/1.3:.2f}",
                  f"last {st.mean(x[-1]['val']['correct'] for x in h)/1.3:.2f}",
                  f"末轮训练损失 {st.mean(x[-1]['loss'] for x in h):.4f}")

    print("== ResNet-18 训练策略")
    val = {}
    for d in pick(model="resnet18", seed=42, batch_size=8):
        c = load(d / "config.json")
        tag = f"partial{c['depth']}" if c["mode"] == "partial" else c["mode"]
        h = load(d / "history.json")
        check_curve(OUT / "figs" / f"curve_{tag}.dat",
            "epoch loss acc\n" + "".join(f"{r['epoch']} {r['loss']:.5f} {r['val']['accuracy']*100:.3f}\n" for r in h))
        val[tag] = {r["image"]: r["label"] == r["prediction"] for r in load(d / "val.json")}
    for t in ("partial1", "full", "scratch"):
        f = sum(val[t][i] and not val["probe"][i] for i in val[t])
        n = sum(val["probe"][i] and not val[t][i] for i in val[t])
        print(t, "相对 probe 多对/多错", f, n, f"p={sign_test(f, n):.3f}")

    print("== 近重复：24x24 RGB 归一化相关系数，含水平镜像")
    sp = load(pick(model=B, seed=2026, folds=1, fraction=1.0)[0] / "split.json")
    names, n = sp["train"] + sp["val"], len(sp["train"])


    def unit(x):
        x = (x - x.mean()).ravel()
        return x / (np.linalg.norm(x) + 1e-9)


    raw = [np.asarray(Image.open(DATA / f).convert("RGB").resize((24, 24), Image.BICUBIC), np.float32) for f in names]
    a, b = np.array([unit(x) for x in raw]), np.array([unit(x[:, ::-1]) for x in raw])
    sim = np.maximum(a @ a.T, a @ b.T)
    np.fill_diagonal(sim, -1)
    for t in (0.95, 0.98, 0.99):
        print(f"阈值 {t}: 训练集内有近重复 {(sim[:n,:n].max(1)>t).sum()} 张，验证图在训练集中有近重复 {(sim[n:,:n].max(1)>t).sum()}/130")
        for m in MODELS:
            near_acc, clean_acc, size = [], [], []
            for s in SEEDS:
                ok = np.array([oof[m, s][f][0] == oof[m, s][f][1] for f in names[:n]])
                fd = np.array([fold[s, f] for f in names[:n]])
                near = ((sim[:n, :n] > t) & (fd[:, None] != fd[None])).any(1)
                near_acc.append(ok[near].mean() * 100); clean_acc.append(ok[~near].mean() * 100); size.append(int(near.sum()))
            print(f"  {m:16s} 有近重复 {st.mean(near_acc):.2f}  剔除后 {st.mean(clean_acc):.2f} ± {st.stdev(clean_acc):.2f}  n={size}")

    print("== 宏平均指标；验证集与折外的差（均为五折实验）")
    CLS = sorted({l for l, _ in oof[A, 2026].values()})
    ms = lambda v: f"{st.mean(v):.2f} ± {st.stdev(v):.2f}"
    for m in MODELS:
        out = []
        for s in SEEDS:
            tp, tn, tq = C.Counter(), C.Counter(), C.Counter()
            for l, p in oof[m, s].values():
                tn[l] += 1; tq[p] += 1; tp[l] += l == p
            out.append([100 * st.mean(x) for x in zip(*[(tp[c] / tq[c], tp[c] / tn[c], 2 * tp[c] / (tn[c] + tq[c])) for c in CLS])])
        v = [st.mean(load(d / "done.json")["val"]["accuracy"] * 100 for d in pick(model=m, folds=5, seed=s)) for s in SEEDS]
        print(m, "P/R/F1", *[ms(x) for x in zip(*out)], "| 验证", ms(v))

    print("== DINOv2 分类头（折外）")
    for h in ("linear", "mlp", "knn", "ridge", "svm"):
        k = [sum(load(d / "done.json")["held"]["correct"] for d, c in RUNS
                 if c["model"] == B and c["head"] == h and c["folds"] == 5 and c["seed"] == s) / 23.13 for s in SEEDS]
        print(h, ms(k))

    print("== 硬投票（平票时取 DINOv2 的预测）与错误重合度")
    for group in (MODELS, ["resnet50", "vit_b_16", B], [A, "resnet18", B]):
        acc = []
        for s in SEEDS:
            ok = 0
            for i, (l, _) in oof[B, s].items():
                ok += vote({m: oof[m, s][i][1] for m in group}) == l
            acc.append(ok / 23.13)
        print(group, ms(acc))
    wrong = {m: {(s, i) for s in SEEDS for i, (l, p) in oof[m, s].items() if l != p} for m in MODELS}
    print("与 DINOv2 错误的 Jaccard:", {m: round(len(wrong[m] & wrong[B]) / len(wrong[m] | wrong[B]), 2) for m in MODELS})
    print("至少一个模型正确:", f"{100 - 100 * len(set.intersection(*wrong.values())) / 6939:.2f}%",
          " MobileNetV2 或 DINOv2 正确:", f"{100 - 100 * len(wrong[A] & wrong[B]) / 6939:.2f}%")

    print("== 核对绘图数据")
    for m in (A, "resnet50", "vit_b_16", B):
        h = [load(d / "history.json") for s in SEEDS for d in pick(model=m, folds=1, seed=s, fraction=0.05)]
        check_curve(OUT / "figs" / f"loss105_{m}.dat",
            "epoch loss\n" + "".join(f"{e+1} {st.mean(x[e]['loss'] for x in h):.5f}\n" for e in range(20)))
    CN = dict(zip(["Plastic Bottle", "Paper", "Glassware", "Metalware", "Cardboard"], ["塑料瓶", "纸张", "玻璃制品", "金属制品", "硬纸板"]))
    tot = {c: sum(1 for m in MODELS for x in wrong[m] if oof[m, x[0]][x[1]][0] == c) for c in CLS}
    order = sorted(CLS, key=lambda c: (c not in HARD, -tot[c]))
    print("类别顺序", order)
    for m in MODELS:
        print(m, [sum(oof[m, s][i][0] == c for s, i in wrong[m]) for c in order])
    g5 = list(CN)
    for m in (A, B):
        mat = np.zeros((6, 6), int)
        for s, i in wrong[m]:
            l, p = oof[m, s][i]
            mat[g5.index(l) if l in g5 else 5, g5.index(p) if p in g5 else 5] += 1
        print(m, mat.tolist())
    for f in ("00_08/00008", "00_08/00014", "00_06/00084", "00_00/00089", "00_08/00099", "00_06/00027"):
        print(f, {m: [oof[m, s][f"train/{f}.jpg"][1] for s in SEEDS] for m in MODELS})
    flip = (a @ b.T) > (a @ a.T)
    pairs = sorted(((sim[i, j], names[i], names[j], bool(flip[i, j])) for i, j in np.argwhere(np.triu(sim > 0.98, 1))), reverse=True)
    print("近重复对", len(pairs), "其中镜像", sum(p[3] for p in pairs))


    large = dict(zip(CLASSES, [c[:2] for c in CODES]))
    for m in [A, B]:
        errors = [(oof[m,s][i]) for s,i in wrong[m]]
        cross = sum(large[y]!=large[p] for y,p in errors)
        print(m, "同大类错误", len(errors)-cross, "大类正确率", 100*(1-cross/6939),
              "玻璃制品和玻璃瓶互混",sum({y,p}=={"Glassware","Glass Bottle"} for y,p in errors))
    jacc = [len(wrong[i]&wrong[j])/len(wrong[i]|wrong[j]) for i,j in combinations(MODELS[:-1],2)]
    print("监督骨干交并比范围",min(jacc),max(jacc))
    print("每类样本数", C.Counter(l for l,p in oof[A,2026].values()))
    for dest,c in RUNS:
        summary = load(dest/"done.json")
        history = load(dest/"history.json")
        assert max(history,key=lambda x:x['val']['correct'])['epoch']==summary['best_epoch']
        split = load(dest/"split.json")
        assert not set(split['train']).intersection(split['held'])
        for k in ['val','held']:
            if not split[k]: continue
            records = load(dest/(k+".json"))
            assert [r["image"] for r in records] == split[k]
            assert len(records)==summary[k]["total"]
            assert sum(r["prediction"]==r["label"] for r in records)==summary[k]["correct"]
    print("核查配置数",len(RUNS))


if __name__ == "__main__":
    main()
