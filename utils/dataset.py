"""统一数据入口。先去重和划分原图，再对训练样本做增强。"""
import hashlib
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms

ROOT = Path(__file__).resolve().parents[1]
CLASSES = (
    "Plastic Bottle", "Hats", "Newspaper", "Cans", "Glassware",
    "Glass Bottle", "Cardboard", "Basketball", "Paper", "Metalware",
    "Disposable Chopsticks", "Lighter", "Broom", "Old Mirror",
    "Toothbrush", "Dirty Cloth", "Seashell", "Ceramic Bowl",
    "Paint bucket", "Battery", "Fluorescent lamp", "Tablet capsules",
    "Orange Peel", "Vegetable Leaf", "Eggshell", "Banana Peel",
)
CODES = tuple(f"{i:02d}_{j:02d}" for i, n in enumerate((10, 8, 4, 4)) for j in range(n))
PREPROCESS = transforms.Compose([
    transforms.Resize((224, 224), interpolation=transforms.InterpolationMode.BILINEAR),
    transforms.ToTensor(),
    transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
])


def default_root():
    for path in (ROOT / "datasets/garbage_26x100",
                 ROOT / "datasets/5fbdf571c06d3433df85ac65-momodel/garbage_26x100"):
        if (path / "train").is_dir():
            return path
    return ROOT / "datasets/garbage_26x100"


@dataclass(frozen=True)
class Sample:
    path: Path
    label: int
    digest: str


def collect(root):
    """去重时保留公开 val，同一张图片的全部视图共用一个索引。"""
    seen = set()

    def read(split):
        rows = []
        for y, code in enumerate(CODES):
            folder = root / split / code
            if not folder.is_dir():
                folder = root / split / CLASSES[y]
            before = len(rows)
            for path in sorted(folder.rglob("*")):
                if not path.is_file() or path.suffix.lower() not in {".png", ".jpg", ".jpeg", ".bmp", ".webp"}:
                    continue
                digest = hashlib.sha256(path.read_bytes()).hexdigest()
                if digest not in seen:
                    rows.append(Sample(path, y, digest))
                    seen.add(digest)
            if before == len(rows):
                raise ValueError(f"{split}/{code} 缺失或去重后为空。请检查 --data {root}")
        return rows

    val = read("val")
    train = read("train")
    return train, val


def fingerprint(samples):
    h = hashlib.sha256()
    for row in samples:
        h.update(f"{row.label} {row.digest}\n".encode())
    return h.hexdigest()


def split_indices(train, seed, folds, fold, fraction, quick=False):
    """每类独立分配五折。同一 seed 与 fold 下，小比例集合为大比例集合的子集。"""
    labels = np.array([s.label for s in train])
    rng = np.random.default_rng(seed)
    selection = np.random.default_rng([seed, fold, 73])
    fit, held = [], []
    for label in range(len(CLASSES)):
        ids = rng.permutation(np.flatnonzero(labels == label))
        if folds > 1:
            if len(ids) < folds:
                raise ValueError(f"{CODES[label]} 的可用样本少于折数")
            mask = np.arange(len(ids)) % folds == fold
            held.extend(ids[mask][:1] if quick else ids[mask])
            ids = ids[~mask]
        count = min(2, len(ids)) if quick else max(1, round(len(ids) * fraction))
        fit.extend(selection.permutation(ids)[:count])
    return sorted(map(int, fit)), sorted(map(int, held))


class Images(Dataset):
    def __init__(self, samples, augmented=False):
        self.samples = samples
        self.augmented = augmented

    def __len__(self):
        return len(self.samples) * (2 if self.augmented else 1)

    def __getitem__(self, i):
        sample = self.samples[i % len(self.samples)]
        with Image.open(sample.path) as im:
            x = PREPROCESS(im.convert("RGB"))
        if i >= len(self.samples):
            x = x.flip(-1)
        return x, sample.label
