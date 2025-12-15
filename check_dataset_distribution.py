"""
author:zhengwenzhe
time:2025/09
"""
"""
数据集分布分析脚本
功能：统计并可视化 ModelNet40 数据集的类别分布情况
"""

import os
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from modelnet40_dataloader import ModelNet40Dataset

# 设置中文字体（避免乱码）
plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False


def visualize_distribution(data_dir='./modelnet40_ply_hdf5_2048'):
    print(f"正在分析数据集分布: {data_dir}")

    # 1. 加载数据集（仅加载标签，不需要加载点云数据，速度快）
    # 注意：这里我们实例化 Dataset，它会自动读取标签
    try:
        train_set = ModelNet40Dataset(data_dir=data_dir, split='train',
                                      num_points=1024, normalize=False, data_augmentation=False)
        test_set = ModelNet40Dataset(data_dir=data_dir, split='test',
                                     num_points=1024, normalize=False, data_augmentation=False)
    except Exception as e:
        print(f"❌ 数据集加载失败: {e}")
        return

    # 2. 统计每个类别的数量
    # train_set.labels 是一个 numpy 数组
    train_labels = train_set.labels
    test_labels = test_set.labels
    class_names = train_set.shape_names
    num_classes = len(class_names)

    # 使用 bincount 统计
    train_counts = np.bincount(train_labels, minlength=num_classes)
    test_counts = np.bincount(test_labels, minlength=num_classes)

    # 3. 数据整理与排序（按训练集数量从大到小排序，以便直观对比）
    # 获取排序后的索引
    sorted_indices = np.argsort(train_counts)[::-1]  # 降序

    sorted_names = [class_names[i] for i in sorted_indices]
    sorted_train_counts = train_counts[sorted_indices]
    sorted_test_counts = test_counts[sorted_indices]

    # 4. 绘图
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(15, 12), sharex=True)

    # 颜色设置
    color_train = '#3498db'  # 蓝色
    color_test = '#e74c3c'  # 红色

    # 绘制训练集分布
    sns.barplot(x=sorted_names, y=sorted_train_counts, ax=ax1, color=color_train, alpha=0.8)
    ax1.set_title(f'ModelNet40 训练集类别分布 (总样本数: {len(train_labels)})', fontsize=14, fontweight='bold')
    ax1.set_ylabel('样本数量', fontsize=12)
    ax1.grid(axis='y', linestyle='--', alpha=0.3)

    # 在柱子上标数值
    for i, v in enumerate(sorted_train_counts):
        ax1.text(i, v + 5, str(v), ha='center', fontsize=9, rotation=90)

    # 绘制测试集分布
    sns.barplot(x=sorted_names, y=sorted_test_counts, ax=ax2, color=color_test, alpha=0.8)
    ax2.set_title(f'ModelNet40 测试集类别分布 (总样本数: {len(test_labels)})', fontsize=14, fontweight='bold')
    ax2.set_ylabel('样本数量', fontsize=12)
    ax2.set_xlabel('类别名称', fontsize=12)
    ax2.set_xticklabels(sorted_names, rotation=90, fontsize=10)
    ax2.grid(axis='y', linestyle='--', alpha=0.3)

    # 在柱子上标数值
    for i, v in enumerate(sorted_test_counts):
        ax2.text(i, v + 2, str(v), ha='center', fontsize=9)

    plt.tight_layout()
    save_path = 'dataset_distribution.png'
    plt.savefig(save_path, dpi=150)
    print(f"✅ 分布图已保存至: {save_path}")

    # 5. 输出具体的 Top 5 和 Bottom 5
    print("\n" + "=" * 40)
    print("数据分布统计摘要")
    print("=" * 40)
    print("【样本最多的 5 个类别】:")
    for i in range(5):
        idx = sorted_indices[i]
        print(f"  {i + 1}. {class_names[idx]}: 训练集 {train_counts[idx]} / 测试集 {test_counts[idx]}")

    print("\n【样本最少的 5 个类别】:")
    for i in range(1, 6):
        idx = sorted_indices[-i]
        print(f"  {i}. {class_names[idx]}: 训练集 {train_counts[idx]} / 测试集 {test_counts[idx]}")

    # 6. 查找您提到的低准确率类别的样本数
    target_classes = ['cup', 'flower_pot', 'radio', 'bowl']
    print("\n【特定低准确率类别统计】:")
    for name in target_classes:
        if name in class_names:
            idx = class_names.index(name)
            print(f"  {name}: 训练集 {train_counts[idx]} / 测试集 {test_counts[idx]}")


if __name__ == "__main__":
    visualize_distribution()