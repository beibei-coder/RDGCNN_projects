"""
独立运行 visualizer_module 生成所有可视化图表
从已有的训练结果中加载数据并生成完整的可视化
"""

import os
import sys
import glob
import torch
import numpy as np
from pathlib import Path

# 导入可视化模块
from visualizer_module import create_visualizer
from rdgcnn_model import RDGCNN_Classification
from modelnet40_dataloader import get_dataloader


def find_experiment_dir(base_dir='./experiments'):
    """查找最新的实验目录"""
    print("正在搜索实验目录...")

    exp_dirs = glob.glob(os.path.join(base_dir, 'rdgcnn_*'))

    if not exp_dirs:
        # 尝试当前目录
        if os.path.exists('./checkpoints'):
            return '.'
        return None

    # 按修改时间排序
    exp_dirs.sort(key=os.path.getmtime, reverse=True)
    return exp_dirs[0]


def load_training_history(exp_dir):
    """加载训练历史数据"""
    print("\n正在加载训练历史...")

    # 尝试多个可能的路径
    history_paths = [
        os.path.join(exp_dir, 'checkpoints', 'training_history.npz'),
        os.path.join(exp_dir, 'training_history.npz'),
        os.path.join(exp_dir, 'checkpoints', 'best_checkpoint.pth'),
        os.path.join(exp_dir, 'checkpoints', 'latest_checkpoint.pth'),
    ]

    for path in history_paths:
        if not os.path.exists(path):
            continue

        try:
            if path.endswith('.npz'):
                # 从 npz 文件加载
                data = np.load(path, allow_pickle=True)
                history = {
                    'epochs': list(data['epochs']),
                    'train_losses': list(data['train_losses']),
                    'test_losses': list(data['test_losses']),
                    'train_accs': list(data['train_accs']),
                    'test_accs': list(data['test_accs']),
                    'best_acc': float(data.get('best_acc', max(data['test_accs']))),
                    'best_epoch': int(data.get('best_epoch', data['epochs'][np.argmax(data['test_accs'])]))
                }
                print(f"✅ 从 {path} 加载训练历史")
                print(f"   Epochs: {len(history['epochs'])}, Best Acc: {history['best_acc']:.4f}")
                return history

            elif path.endswith('.pth'):
                # 从 checkpoint 加载
                checkpoint = torch.load(path, map_location='cpu')
                if 'history' in checkpoint:
                    history = checkpoint['history']
                    print(f"✅ 从 {path} 加载训练历史")
                    print(f"   Epochs: {len(history.get('epochs', []))}, Best Acc: {history.get('best_acc', 0):.4f}")
                    return history

        except Exception as e:
            print(f"   ⚠️  读取 {path} 失败: {e}")
            continue

    print("❌ 未找到训练历史文件")
    return None


def load_model_and_evaluate(exp_dir, data_dir):
    """加载模型并进行评估（用于生成混淆矩阵等）"""
    print("\n正在加载模型进行详细评估...")

    # 查找 checkpoint
    checkpoint_paths = [
        os.path.join(exp_dir, 'checkpoints', 'best_checkpoint.pth'),
        os.path.join(exp_dir, 'checkpoints', 'latest_checkpoint.pth'),
    ]

    checkpoint_path = None
    for path in checkpoint_paths:
        if os.path.exists(path):
            checkpoint_path = path
            break

    if not checkpoint_path:
        print("⚠️  未找到模型checkpoint，跳过详细评估")
        return None, None, None, None

    # 检查数据集
    if not data_dir or not os.path.exists(data_dir):
        print("⚠️  数据集不存在，跳过详细评估")
        return None, None, None, None

    try:
        # 加载模型
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        model = RDGCNN_Classification(num_classes=40, k=20, rank=12).to(device)

        checkpoint = torch.load(checkpoint_path, map_location=device)
        if 'model_state_dict' in checkpoint:
            model.load_state_dict(checkpoint['model_state_dict'])
        else:
            model.load_state_dict(checkpoint)

        model.eval()
        print(f"✅ 模型加载成功: {checkpoint_path}")

        # 加载测试数据
        test_loader = get_dataloader(
            data_dir=data_dir,
            split='test',
            batch_size=32,
            num_workers=0,
            shuffle=False
        )

        print(f"✅ 数据集加载成功: {len(test_loader.dataset)} 样本")

        # 评估模型
        print("   正在评估模型...")
        all_preds = []
        all_labels = []
        class_correct = {}
        class_total = {}

        with torch.no_grad():
            for points, labels in test_loader:
                points = points.to(device).transpose(2, 1)
                labels = labels.to(device)

                logits = model(points)
                preds = logits.max(1)[1]

                all_preds.extend(preds.cpu().numpy())
                all_labels.extend(labels.cpu().numpy())

                # 按类别统计
                for i in range(labels.size(0)):
                    label = labels[i].item()
                    class_total[label] = class_total.get(label, 0) + 1
                    if preds[i].eq(labels[i]):
                        class_correct[label] = class_correct.get(label, 0) + 1

        all_preds = np.array(all_preds)
        all_labels = np.array(all_labels)

        # 计算类别准确率
        class_accuracies = {}
        for label in class_total:
            class_accuracies[label] = class_correct.get(label, 0) / class_total[label]

        overall_acc = (all_preds == all_labels).mean()
        print(f"✅ 评估完成: 整体准确率 {overall_acc:.4f}")

        class_names = test_loader.dataset.shape_names

        return all_labels, all_preds, class_accuracies, class_names

    except Exception as e:
        print(f"❌ 评估失败: {e}")
        import traceback
        traceback.print_exc()
        return None, None, None, None


def generate_all_visualizations(exp_dir, data_dir='./modelnet40_ply_hdf5_2048'):
    """生成所有可视化图表"""

    # 1. 加载训练历史
    history = load_training_history(exp_dir)

    if history is None:
        print("\n❌ 无法加载训练历史，无法生成可视化")
        print("请确保:")
        print("  1. 已经运行过训练脚本")
        print("  2. 存在以下文件之一:")
        print("     - checkpoints/training_history.npz")
        print("     - checkpoints/best_checkpoint.pth")
        return

    # 2. 创建保存目录
    results_dir = os.path.join(exp_dir, 'visualization_results')
    os.makedirs(results_dir, exist_ok=True)
    print(f"\n图表将保存到: {os.path.abspath(results_dir)}")

    # 3. 创建可视化器
    print("\n创建可视化器...")
    visualizer = create_visualizer(save_dir=results_dir, enable_real_time=False)

    # 4. 生成训练历史图表
    print("\n" + "=" * 70)
    print("开始生成可视化图表...")
    print("=" * 70)

    print("\n[1/4] 生成训练历史曲线...")
    visualizer.plot_training_history(history)

    # 5. 加载模型并评估（可选）
    y_true, y_pred, class_accs, class_names = load_model_and_evaluate(exp_dir, data_dir)

    if y_true is not None and y_pred is not None:
        print("\n[2/4] 生成混淆矩阵...")
        visualizer.plot_confusion_matrix(y_true, y_pred, class_names)

        print("\n[3/4] 生成类别准确率图...")
        visualizer.plot_class_accuracies(class_accs, class_names)
    else:
        print("\n[2/4] 跳过混淆矩阵（需要模型和数据集）")
        print("[3/4] 跳过类别准确率图（需要模型和数据集）")

    # 6. 生成训练报告
    print("\n[4/4] 生成训练报告...")

    # 获取模型信息
    model_info = {}
    checkpoint_path = os.path.join(exp_dir, 'checkpoints', 'best_checkpoint.pth')
    if os.path.exists(checkpoint_path):
        try:
            checkpoint = torch.load(checkpoint_path, map_location='cpu')
            if 'model_state_dict' in checkpoint:
                state_dict = checkpoint['model_state_dict']
                total_params = sum(p.numel() for p in state_dict.values())
                model_info = {'total_params': total_params}
        except:
            pass

    # 获取配置信息
    config = {}
    if os.path.exists(checkpoint_path):
        try:
            checkpoint = torch.load(checkpoint_path, map_location='cpu')
            config = checkpoint.get('config', {})
        except:
            pass

    visualizer.create_training_report(history, model_info, config)

    # 7. 完成
    print("\n" + "=" * 70)
    print("🎉 所有可视化图表生成完成！")
    print(f"📁 保存位置: {os.path.abspath(results_dir)}")
    print("=" * 70)

    # 列出生成的文件
    print("\n生成的文件:")
    for file in sorted(os.listdir(results_dir)):
        filepath = os.path.join(results_dir, file)
        if os.path.isfile(filepath):
            size_kb = os.path.getsize(filepath) / 1024
            print(f"  ✓ {file} ({size_kb:.1f} KB)")


def main():
    print("=" * 70)
    print("RDGCNN 可视化图表生成工具")
    print("=" * 70)

    # 1. 查找实验目录
    exp_dir = find_experiment_dir()

    if exp_dir is None:
        print("\n❌ 未找到实验目录")
        print("\n请确保:")
        print("  1. 已经运行过训练脚本 (main_training_script.py)")
        print("  2. 实验目录存在于 ./experiments/ 或当前目录有 ./checkpoints/")
        return

    print(f"✅ 找到实验目录: {exp_dir}")

    # 2. 数据集路径
    data_dir = './modelnet40_ply_hdf5_2048'
    if not os.path.exists(data_dir):
        print(f"⚠️  数据集目录不存在: {data_dir}")
        print("   将只生成训练历史图，跳过混淆矩阵和类别准确率")
        response = input("\n是否继续? (y/n): ")
        if response.lower() != 'y':
            return

    # 3. 生成所有可视化
    generate_all_visualizations(exp_dir, data_dir)


if __name__ == '__main__':
    try:
        main()
    except KeyboardInterrupt:
        print("\n\n用户中断")
    except Exception as e:
        print(f"\n❌ 程序出错: {e}")
        import traceback
        traceback.print_exc()