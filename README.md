# 26 类垃圾图像分类

本地完整工程包含全部原图、六种预训练骨干、234 组最佳检查点、逐图预测、实验指标、作图代码与论文。单独阅读时打开 [论文](paper/main.pdf) 和 [核查清单](result/metrics/CHECK.md)。

GitHub 版本保留原图、源码、默认推理检查点、实验记录和论文。预训练权重在首次使用时自动下载，其余实验检查点和特征缓存可通过训练重新生成。

如果使用分包版，将工程包和补充权重包解压到同一父目录，合并同名 Garbage-Classification 目录。补充包仅含 ResNet-50 和 ViT-B/16 的预训练权重。两包合并后可离线使用全部模型。本地已整理好的目录无需再次解压。

## 使用

在项目根目录使用安装了依赖的 Python 环境。建议 Python 3.11 以上。本次验证使用 Python 3.14、PyTorch 2.11.0、torchvision 0.26.0 和 CUDA。按硬件选择 PyTorch 构建。

~~~powershell
python -m pip install -r requirements.txt
python main.py datasets/garbage_26x100/val/00_01/00037.jpg
python evaluate.py
python run_all.py --plan
~~~

交付时默认推理模型为 DINOv2-S/14 加线性头，全量训练，种子 42。默认模型指针为 result/checkpoints/latest.txt，后续执行训练会更新。显式选择模型时，用 --checkpoint 指向对应 best.pt。对五折检查点额外添加 --split held 可复测该折。

## 训练与续跑

~~~powershell
python run_all.py
~~~

总入口执行 234 组配置。已有相同配置、数据和设备的完整结果会跳过。中断后再次运行同一命令即可继续。要隔离新实验，可使用 python run_all.py --out result_new。缺少预训练文件时模型加载器会尝试从原始来源下载并验证哈希。训练时会生成特征缓存和断点，交付版不含这些过程文件。

~~~powershell
python train.py --config configs/dinov2.yaml --smoke
python train.py --config configs/resnet18.yaml --mode partial --depth 1 --batch-size 8 --accum 4 --amp
python experiments/compare_models.py --plan
python experiments/ablation_datasize.py --plan
python experiments/ablation_finetune.py --plan
python experiments/ablation_heads.py --plan
~~~

去掉 --plan 执行对应组。骨干比较含 6 组单次基准和 90 组交叉验证。数据量实验 72 组，微调实验 6 组。单独运行分类头实验包含 75 组，其中 15 组线性头与骨干比较共享，总入口只执行一次。命令行显式选项优先于 YAML。--amp 仅用于 CUDA 微调或随机初始化。

## 数据、模型与报告

- datasets/garbage_26x100 保存课程原图和原始标签。utils/dataset.py 统一处理文件去重、分层划分、嵌套子集与翻转视图。
- models/backbones.py 和 models/dino.py 负责骨干及权重，models/heads.py 定义分类头，models/ensemble.py 实现折外投票。utils/engine.py 负责特征提取、优化和断点恢复。utils/metrics.py 负责评估。
- result/checkpoints/pretrained 存放原始预训练权重。每组最终模型在 result/checkpoints/模型/配置/best.pt。对应的训练记录和预测在 result/metrics/runs/模型/配置。可按 [实验索引](result/metrics/experiments.csv) 查询交付时的全部运行。
- result/features 是可重建的特征缓存目录。result/figures 保存新增散点图、叠加热图及原始响应矩阵。result/metrics 保存核查结果、坐标和图表数据。
- paper/main.tex 是原始双栏论文的增补版。原有 figs、images、refs.bib 继续按上传版本的相对路径使用。references.bib 是同内容的副本。新增图 10 和图 11 放在 paper/figures。

## 复核与编译

~~~powershell
python -m utils.audit
python -m utils.visualization
cd paper
latexmk -xelatex -interaction=nonstopmode -halt-on-error main.tex
~~~

复核脚本根据随包记录重新统计，并核对随附曲线。可视化默认从本工程权重提取特征，不更新网络参数。可用 --only tsne 或 --only attention 只重建一类图。与本次一致的投影环境为 scikit-learn 1.10.0，随机种子 42。不同版本或线程环境可能导致二维布局略有变化。编译已有论文不需要运行任何 Python 命令。
