"""
author:zhengwenzhe
time:2025/09
"""
"""
快速测试脚本 - 验证 ModelNet40 数据集是否可以正常加载
运行此脚本来检查您的数据集是否配置正确
"""

import os
import sys


def test_data_loading():
    """测试数据加载功能"""
    print("=" * 60)
    print("ModelNet40 数据集快速测试")
    print("=" * 60)

    # 检查数据目录
    DATA_DIR = './modelnet40_ply_hdf5_2048'  # 修改为您的数据路径

    print(f"\n1. 检查数据目录: {DATA_DIR}")
    if not os.path.exists(DATA_DIR):
        print(f"   ❌ 错误: 数据目录不存在！")
        print(f"   请修改脚本中的 DATA_DIR 变量为正确的路径")
        return False
    print(f"   ✅ 数据目录存在")

    # 检查必要文件
    print(f"\n2. 检查必要文件:")
    required_files = [
        'shape_names.txt',
        'train_files.txt',
        'test_files.txt'
    ]

    for file in required_files:
        file_path = os.path.join(DATA_DIR, file)
        if os.path.exists(file_path):
            print(f"   ✅ {file}")
        else:
            print(f"   ❌ {file} 不存在")
            return False

    # 检查 H5 文件
    print(f"\n3. 检查 H5 数据文件:")
    h5_files = [f for f in os.listdir(DATA_DIR) if f.endswith('.h5')]
    if len(h5_files) == 0:
        print(f"   ❌ 未找到 .h5 文件")
        return False
    print(f"   ✅ 找到 {len(h5_files)} 个 H5 文件")
    for f in sorted(h5_files):
        print(f"      - {f}")

    # 尝试导入必要的库
    print(f"\n4. 检查 Python 依赖:")
    try:
        import torch
        print(f"   ✅ PyTorch {torch.__version__}")
    except ImportError:
        print(f"   ❌ PyTorch 未安装")
        print(f"      请运行: pip install torch")
        return False

    try:
        import h5py
        print(f"   ✅ h5py {h5py.__version__}")
    except ImportError:
        print(f"   ❌ h5py 未安装")
        print(f"      请运行: pip install h5py")
        return False

    try:
        import numpy as np
        print(f"   ✅ NumPy {np.__version__}")
    except ImportError:
        print(f"   ❌ NumPy 未安装")
        return False

    # 尝试加载数据
    print(f"\n5. 测试数据加载:")
    try:
        from modelnet40_dataloader import ModelNet40Dataset

        dataset = ModelNet40Dataset(
            data_dir=DATA_DIR,
            split='train',
            num_points=1024,
            normalize=True,
            data_augmentation=False
        )
        print(f"   ✅ 成功加载训练集")
        print(f"      - 样本数: {len(dataset)}")
        print(f"      - 类别数: {len(dataset.shape_names)}")

        # 测试获取单个样本
        points, label = dataset[0]
        print(f"   ✅ 成功获取样本")
        print(f"      - 点云形状: {points.shape}")
        print(f"      - 标签: {label} ({dataset.shape_names[label]})")

    except Exception as e:
        print(f"   ❌ 加载失败: {e}")
        import traceback
        traceback.print_exc()
        return False

    # 测试 DataLoader
    print(f"\n6. 测试 DataLoader:")
    try:
        from modelnet40_dataloader import get_dataloader

        train_loader = get_dataloader(
            data_dir=DATA_DIR,
            batch_size=4,
            num_points=1024,
            num_workers=0,  # Windows 兼容
            shuffle=True,
            split='train'
        )

        # 获取一个批次
        points_batch, labels_batch = next(iter(train_loader))
        print(f"   ✅ 成功创建 DataLoader")
        print(f"      - 批次点云形状: {points_batch.shape}")
        print(f"      - 批次标签形状: {labels_batch.shape}")

    except Exception as e:
        print(f"   ❌ DataLoader 失败: {e}")
        import traceback
        traceback.print_exc()
        return False

    return True


if __name__ == '__main__':
    print("\n" + "🚀 开始测试..." + "\n")

    success = test_data_loading()

    print("\n" + "=" * 60)
    if success:
        print("✅ 所有测试通过！数据集配置正确！")
        print("\n您现在可以:")
        print("  1. 运行 python modelnet40_dataloader.py 查看详细示例")
        print("  2. 运行 python visualize_modelnet40.py 进行可视化")
        print("  3. 在您的训练代码中导入使用")
    else:
        print("❌ 测试失败！请检查上述错误信息")
        print("\n常见问题解决:")
        print("  1. 确认数据集路径是否正确")
        print("  2. 确认所有依赖是否已安装")
        print("  3. 确认数据集文件是否完整")
    print("=" * 60)