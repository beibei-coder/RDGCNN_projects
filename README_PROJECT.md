# RDGCNN & ModelNet40 完整项目

本项目包含两部分内容：
1. **ModelNet40 数据集加载器** - 基础的点云数据加载工具
2. **RDGCNN 模型复现** - 论文复现代码

---

## 📦 项目结构

```
项目文件/
├── 📊 数据加载相关
│   ├── modelnet40_dataloader.py      # ModelNet40 数据加载器
│   ├── visualize_modelnet40.py       # 数据可视化工具
│   └── test_data_loading.py          # 数据加载测试
│
├── 🧠 RDGCNN 模型相关
│   ├── rdgcnn_model.py               # RDGCNN 模型实现
│   ├── train_rdgcnn.py               # 训练脚本
│   ├── evaluate_rdgcnn.py            # 评估脚本
│   └── test_rdgcnn.py                # 模型测试
│
├── 🚀 快速启动脚本
│   ├── run_rdgcnn.sh                 # Linux/Mac 启动脚本
│   └── run_rdgcnn.bat                # Windows 启动脚本
│
├── 📖 文档
│   ├── README.md                     # 本文件
│   ├── QUICKSTART.md                 # 快速入门指南
│   └── README_RDGCNN.md              # RDGCNN 详细文档
│
└── 📋 配置文件
    └── requirements.txt              # Python 依赖
```

---

## 🎯 选择您的需求

### 选项 1: 只需要 ModelNet40 数据加载

如果您只是想加载和使用 ModelNet40 数据集：

**查看文档**: 原 `README.md`（ModelNet40 数据加载器使用指南）

**核心文件**:
- `modelnet40_dataloader.py` - 数据加载器
- `visualize_modelnet40.py` - 可视化工具
- `test_data_loading.py` - 测试脚本

**快速开始**:
```python
from modelnet40_dataloader import get_dataloader

train_loader = get_dataloader(
    data_dir='./modelnet40_ply_hdf5_2048',
    batch_size=32,
    split='train'
)
```

---

### 选项 2: 复现 RDGCNN 论文

如果您想复现论文中的 ModelNet40 分类任务：

**查看文档**: 
- `QUICKSTART.md` - 5 分钟快速入门
- `README_RDGCNN.md` - 详细实现文档

**核心文件**:
- `rdgcnn_model.py` - 模型实现
- `train_rdgcnn.py` - 训练脚本
- `evaluate_rdgcnn.py` - 评估脚本

**快速开始**:
```bash
# Linux/Mac
bash run_rdgcnn.sh

# Windows
run_rdgcnn.bat

# 或直接运行
python train_rdgcnn.py --epochs 50 --save_model
```

---

## 🚀 快速安装

### 1. 安装依赖

```bash
pip install -r requirements.txt
```

或手动安装核心包：
```bash
pip install torch numpy h5py tqdm matplotlib seaborn scikit-learn
```

### 2. 准备数据集

下载 ModelNet40 HDF5 格式数据集：
```bash
wget https://shapenet.cs.stanford.edu/media/modelnet40_ply_hdf5_2048.zip
unzip modelnet40_ply_hdf5_2048.zip
```

### 3. 测试安装

```bash
# 测试数据加载
python test_data_loading.py

# 测试 RDGCNN 模型
python test_rdgcnn.py
```

---

## 📊 论文结果对比

基于论文：**Random memristor-based dynamic graph CNN for efficient point cloud learning at the edge**

| 指标 | DGCNN (Baseline) | RDGCNN (论文) |
|------|------------------|---------------|
| 测试准确率 | 91.45% | 89.75% |
| 总参数量 | 2.81M | 2.81M |
| 可训练参数 | 2.81M | 0.21M |
| 参数减少 | - | **92.5%** |
| 训练复杂度降低 | - | **96.4%** |
| 能耗降低 | - | **54.2%** |

---

## 🔬 主要特点

### RDGCNN 创新点

1. **Random EdgeConv**: 使用固定随机权重，无需训练
2. **Splitted Convolution**: 通过低秩分解减少参数
3. **动态图更新**: 基于特征空间的 K-NN
4. **高效训练**: 只训练分类头

### 代码实现亮点

- ✅ 严格遵循论文配置
- ✅ 完整的数据加载和增强
- ✅ 详细的测试和评估脚本
- ✅ 清晰的代码注释
- ✅ 跨平台支持（Linux/Mac/Windows）

---

## 📚 详细文档

| 文档 | 内容 |
|------|------|
| `QUICKSTART.md` | 5 分钟快速入门 |
| `README_RDGCNN.md` | RDGCNN 完整实现文档 |
| 原 `README.md` | ModelNet40 数据加载器文档 |

---

## 🛠️ 使用示例

### 示例 1: 加载数据

```python
from modelnet40_dataloader import ModelNet40Dataset

# 创建数据集
dataset = ModelNet40Dataset(
    data_dir='./modelnet40_ply_hdf5_2048',
    split='train',
    num_points=1024,
    normalize=True,
    data_augmentation=True
)

# 获取样本
points, label = dataset[0]
print(f"点云形状: {points.shape}")  # (1024, 3)
print(f"类别: {dataset.shape_names[label]}")
```

### 示例 2: 训练 RDGCNN

```python
from rdgcnn_model import RDGCNN_Classification

# 创建模型
model = RDGCNN_Classification(
    num_classes=40,
    k=20,        # K-NN 邻居数
    rank=12,     # Splitted conv rank
    dropout_rate=0.5
)

# 查看参数
total_params = sum(p.numel() for p in model.parameters())
trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
print(f"可训练参数比例: {trainable_params/total_params*100:.2f}%")
```

### 示例 3: 完整训练流程

```bash
# 1. 测试环境
python test_rdgcnn.py

# 2. 快速训练（50 epochs）
python train_rdgcnn.py --epochs 50 --save_model

# 3. 评估模型
python evaluate_rdgcnn.py \
    --checkpoint checkpoints/rdgcnn_best.pth \
    --visualize

# 4. 查看结果
# 查看 results/ 文件夹中的可视化结果
```

---

## ⚙️ 配置参数

### 数据参数
- `--num_points`: 每个点云的点数（默认: 1024）
- `--data_dir`: 数据集路径

### 模型参数
- `--k`: K-NN 邻居数（默认: 20）
- `--rank`: Splitted conv 的 rank（默认: 12）
- `--dropout`: Dropout 率（默认: 0.5）

### 训练参数（论文配置）
- `--batch_size`: 32
- `--epochs`: 250
- `--lr`: 0.1 (初始学习率)
- `--lr_min`: 0.001 (最小学习率)
- `--momentum`: 0.9

---

## 🐛 故障排除

### 问题 1: 内存不足

```bash
# 减小 batch size
python train_rdgcnn.py --batch_size 16

# 减少点数
python train_rdgcnn.py --num_points 512
```

### 问题 2: Windows 多进程错误

```bash
python train_rdgcnn.py --num_workers 0
```

### 问题 3: CUDA out of memory

```bash
# 使用 CPU 训练
export CUDA_VISIBLE_DEVICES=""
python train_rdgcnn.py
```

---

## 📖 论文引用

```bibtex
@article{yu2024random,
  title={Random memristor-based dynamic graph CNN for efficient point cloud learning at the edge},
  author={Yu, Yifei and Wang, Shaocong and Xu, Meng and others},
  journal={npj Unconventional Computing},
  volume={1},
  number={1},
  pages={6},
  year={2024},
  publisher={Nature Publishing Group}
}
```

论文链接: https://doi.org/10.1038/s44335-024-00006-0

---

## 📞 获取帮助

1. **查看文档**:
   - `QUICKSTART.md` - 快速入门
   - `README_RDGCNN.md` - 详细文档

2. **运行测试**:
   ```bash
   python test_rdgcnn.py
   ```

3. **查看示例**:
   - 数据加载: `visualize_modelnet40.py`
   - 模型测试: `rdgcnn_model.py`

---

## ✅ 待办清单

开始使用前，请确认：

- [ ] 已安装所有依赖 (`pip install -r requirements.txt`)
- [ ] 已下载 ModelNet40 数据集
- [ ] 数据集路径正确 (`./modelnet40_ply_hdf5_2048`)
- [ ] 运行测试通过 (`python test_rdgcnn.py`)
- [ ] 查看了相关文档

---

**祝您使用愉快！** 🎉

如有任何问题，请先查看相关文档或运行测试脚本。
