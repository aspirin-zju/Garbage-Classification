"""独立运行实验组，参数与 run_all.py 一致。"""
from pathlib import Path
import sys

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from run_all import main

if __name__ == "__main__":
    sys.exit(main("datasize"))
