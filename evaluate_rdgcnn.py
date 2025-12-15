"""
author:zhengwenzhe
time:2025/09
"""
"""
RDGCNN 模型评估和可视化脚本
"""

import os
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix
import seaborn as sns
from tqdm import tqdm
import argparse

from rdgcnn_model import RDGCNN_Classification
from modelnet40_dataloader import ModelNet40Dataset


def evaluate_model(model, test_loader, device):
    """详细评估模型性能"""
    model.eval()

    all_preds = []
    all_labels = []

    with torch.no_grad():
        for data, label in tqdm(test_loader, desc='评估中'):
            data, label = data.to(device), label.to(device)
            data = data.transpose(2, 1)

            logits = model(data)
            preds = logits.max(dim=1)[1]

            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(label.cpu().numpy())

    all_preds = np.array(all_preds)
    all_labels = np.array(all_labels)

    # 计算整体准确率
    overall_acc = (all_preds == all_labels).mean()

    # 计算每个类别的准确率
    class_accs = []
    for i in range(40):
        mask = all_labels == i
        if mask.sum() > 0:
            class_acc = (all_preds[mask] == all_labels[mask]).mean()
            class_accs.append(class_acc)
        else:
            class_accs.append(0.0)

    return overall_acc, class_accs, all_preds, all_labels


def plot_confusion_matrix(all_labels, all_preds, class_names, save_path='confusion_matrix.png'):
    """绘制混淆矩阵"""
    cm = confusion_matrix(all_labels, all_preds)

    # 归一化
    cm_normalized = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]

    plt.figure(figsize=(20, 16))
    sns.heatmap(cm_normalized, annot=False, fmt='.2f', cmap='Blues',
                xticklabels=class_names, yticklabels=class_names,
                cbar_kws={'label': 'Normalized Count'})
    plt.xlabel('Predicted', fontsize=14)
    plt.ylabel('Actual', fontsize=14)
    plt.title('Confusion Matrix - RDGCNN on ModelNet40', fontsize=16)
    plt.xticks(rotation=90, fontsize=8)
    plt.yticks(rotation=0, fontsize=8)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f"混淆矩阵已保存到: {save_path}")
    plt.close()


def plot_training_history(history_path='checkpoints/training_history.npz',
                          save_path='training_history.png'):
    """绘制训练历史"""
    data = np.load(history_path)

    train_losses = data['train_losses']
    train_accs = data['train_accs']
    test_losses = data['test_losses']
    test_accs = data['test_accs']

    epochs = np.arange(1, len(train_losses) + 1)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5))

    # Loss 曲线
    ax1.plot(epochs, train_losses, label='Train Loss', linewidth=2)
    ax1.plot(epochs, test_losses, label='Test Loss', linewidth=2)
    ax1.set_xlabel('Epoch', fontsize=12)
    ax1.set_ylabel('Loss', fontsize=12)
    ax1.set_title('Training and Test Loss', fontsize=14)
    ax1.legend(fontsize=10)
    ax1.grid(True, alpha=0.3)

    # Accuracy 曲线
    ax2.plot(epochs, train_accs, label='Train Accuracy', linewidth=2)
    ax2.plot(epochs, test_accs, label='Test Accuracy', linewidth=2)
    ax2.set_xlabel('Epoch', fontsize=12)
    ax2.set_ylabel('Accuracy', fontsize=12)
    ax2.set_title('Training and Test Accuracy', fontsize=14)
    ax2.legend(fontsize=10)
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f"训练历史曲线已保存到: {save_path}")
    plt.close()


def plot_class_accuracy(class_accs, class_names, save_path='class_accuracy.png'):
    """绘制每个类别的准确率"""
    plt.figure(figsize=(20, 8))

    x = np.arange(len(class_names))
    colors = plt.cm.viridis(np.linspace(0, 1, len(class_names)))

    bars = plt.bar(x, class_accs, color=colors, alpha=0.8, edgecolor='black')

    plt.xlabel('Class', fontsize=14)
    plt.ylabel('Accuracy', fontsize=14)
    plt.title('Per-Class Accuracy - RDGCNN on ModelNet40', fontsize=16)
    plt.xticks(x, class_names, rotation=90, fontsize=10)
    plt.ylim([0, 1])
    plt.axhline(y=np.mean(class_accs), color='r', linestyle='--',
                linewidth=2, label=f'Mean Accuracy: {np.mean(class_accs):.4f}')
    plt.legend(fontsize=12)
    plt.grid(True, alpha=0.3, axis='y')
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f"类别准确率图已保存到: {save_path}")
    plt.close()


def main(args):
    # 设置设备
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"使用设备: {device}")

    # 加载测试数据集
    print("\n加载测试数据集...")
    test_dataset = ModelNet40Dataset(
        data_dir=args.data_dir,
        split='test',
        num_points=args.num_points,
        normalize=True,
        data_augmentation=False
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True
    )

    print(f"测试集样本数: {len(test_dataset)}")

    # 创建模型
    print("\n创建模型...")
    model = RDGCNN_Classification(
        num_classes=40,
        k=args.k,
        rank=args.rank,
        dropout_rate=0.0  # 测试时不使用 dropout
    ).to(device)

    # 加载权重
    print(f"\n加载模型权重: {args.checkpoint}")
    checkpoint = torch.load(args.checkpoint, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    print(f"加载的模型 - Epoch: {checkpoint['epoch']}, Test Acc: {checkpoint['test_acc']:.4f}")

    # 评估模型
    print("\n开始评估...")
    overall_acc, class_accs, all_preds, all_labels = evaluate_model(model, test_loader, device)

    print("\n" + "=" * 60)
    print("评估结果")
    print("=" * 60)
    print(f"整体准确率: {overall_acc:.4f} ({overall_acc * 100:.2f}%)")
    print(f"平均类别准确率: {np.mean(class_accs):.4f}")
    print(f"最高类别准确率: {np.max(class_accs):.4f}")
    print(f"最低类别准确率: {np.min(class_accs):.4f}")

    # 打印每个类别的准确率
    print("\n每个类别的准确率:")
    class_names = test_dataset.shape_names
    for i, (name, acc) in enumerate(zip(class_names, class_accs)):
        print(f"  {i:2d} - {name:20s}: {acc:.4f}")

    # 可视化
    if args.visualize:
        os.makedirs('results', exist_ok=True)

        print("\n生成可视化...")

        # 混淆矩阵
        plot_confusion_matrix(all_labels, all_preds, class_names,
                              save_path='results/confusion_matrix.png')

        # 类别准确率
        plot_class_accuracy(class_accs, class_names,
                            save_path='results/class_accuracy.png')

        # 训练历史（如果存在）
        if os.path.exists('checkpoints/training_history.npz'):
            plot_training_history(save_path='results/training_history.png')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='RDGCNN ModelNet40 评估')

    parser.add_argument('--data_dir', type=str, default='./modelnet40_ply_hdf5_2048',
                        help='数据集路径')
    parser.add_argument('--checkpoint', type=str, default='checkpoints/rdgcnn_best.pth',
                        help='模型检查点路径')
    parser.add_argument('--num_points', type=int, default=1024,
                        help='每个点云的点数')
    parser.add_argument('--k', type=int, default=20,
                        help='K-nearest neighbors')
    parser.add_argument('--rank', type=int, default=12,
                        help='Splitted convolution 的 rank')
    parser.add_argument('--batch_size', type=int, default=32,
                        help='Batch size')
    parser.add_argument('--num_workers', type=int, default=4,
                        help='DataLoader workers')
    parser.add_argument('--visualize', action='store_true',
                        help='是否生成可视化')

    args = parser.parse_args()

    main(args)