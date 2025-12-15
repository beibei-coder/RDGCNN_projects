"""
author:zhengwenzhe
time:2025/09
"""
# !/usr/bin/env python3
"""
RDGCNN ModelNet40 主训练脚本 - 模块化版本
整合所有组件，提供清晰的训练流程

使用示例:
python main_train.py --data_dir ./modelnet40_ply_hdf5_2048 --epochs 250 --batch_size 32
"""

import argparse
import os
import sys
import torch
import numpy as np
from datetime import datetime

# 导入我们的模块
from rdgcnn_model import RDGCNN_Classification
from train_rdgcnn import create_trainer, DEFAULT_CONFIG
from visualizer_module import create_visualizer
from modelnet40_dataloader import get_dataloader


def parse_args():
    """解析命令行参数"""
    parser = argparse.ArgumentParser(description='RDGCNN ModelNet40 训练 - 模块化版本')

    # 数据设置
    parser.add_argument('--data_dir', type=str, default='./modelnet40_ply_hdf5_2048',
                        help='ModelNet40数据集路径')
    parser.add_argument('--num_points', type=int, default=1024,
                        help='每个点云的点数')
    parser.add_argument('--batch_size', type=int, default=32,
                        help='批次大小')
    parser.add_argument('--num_workers', type=int, default=4,
                        help='数据加载器进程数')

    # 模型设置
    parser.add_argument('--k', type=int, default=20,
                        help='K近邻数量')
    parser.add_argument('--rank', type=int, default=12,
                        help='分解卷积的rank')
    parser.add_argument('--dropout', type=float, default=0.5,
                        help='Dropout率')
    parser.add_argument('--num_classes', type=int, default=40,
                        help='分类数量')

    # 训练设置
    parser.add_argument('--epochs', type=int, default=250,
                        help='训练轮数')
    parser.add_argument('--learning_rate', type=float, default=0.1,
                        help='学习率')
    parser.add_argument('--weight_decay', type=float, default=1e-4,
                        help='权重衰减')
    parser.add_argument('--optimizer', type=str, default='sgd',
                        choices=['adam', 'sgd'], help='优化器')
    parser.add_argument('--scheduler', type=str, default='cosine',
                        choices=['step', 'cosine', 'none'], help='学习率调度器')
    parser.add_argument('--step_size', type=int, default=20,
                        help='StepLR的step_size')
    parser.add_argument('--gamma', type=float, default=0.7,
                        help='StepLR的gamma')

    # 输出设置
    parser.add_argument('--output_dir', type=str, default='./experiments',
                        help='实验输出目录')
    parser.add_argument('--exp_name', type=str, default=None,
                        help='实验名称（默认自动生成）')
    parser.add_argument('--save_freq', type=int, default=20,
                        help='模型保存频率')
    parser.add_argument('--print_freq', type=int, default=10,
                        help='日志打印频率')

    # 可视化设置
    parser.add_argument('--enable_real_time_vis', action='store_true',
                        help='启用实时可视化')
    parser.add_argument('--disable_vis', action='store_true',
                        help='禁用所有可视化')

    # 其他设置
    parser.add_argument('--device', type=str, default='auto',
                        help='计算设备 (auto, cuda, cpu)')
    parser.add_argument('--seed', type=int, default=42,
                        help='随机种子')
    parser.add_argument('--resume', type=str, default=None,
                        help='从检查点恢复训练')
    parser.add_argument('--eval_only', action='store_true',
                        help='仅进行评估')

    return parser.parse_args()


def setup_experiment(args):
    """设置实验环境"""
    # 生成实验名称
    if args.exp_name is None:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        args.exp_name = f"rdgcnn_k{args.k}_rank{args.rank}_lr{args.learning_rate}_{timestamp}"

    # 创建实验目录
    exp_dir = os.path.join(args.output_dir, args.exp_name)
    os.makedirs(exp_dir, exist_ok=True)

    # 创建子目录
    checkpoints_dir = os.path.join(exp_dir, 'checkpoints')
    results_dir = os.path.join(exp_dir, 'results')
    logs_dir = os.path.join(exp_dir, 'logs')

    for dir_path in [checkpoints_dir, results_dir, logs_dir]:
        os.makedirs(dir_path, exist_ok=True)

    # 设置随机种子
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(args.seed)
        torch.cuda.manual_seed_all(args.seed)

    print(f"实验设置完成:")
    print(f"  实验名称: {args.exp_name}")
    print(f"  实验目录: {os.path.abspath(exp_dir)}")
    print(f"  随机种子: {args.seed}")

    return exp_dir, checkpoints_dir, results_dir, logs_dir


def create_datasets(args):
    """创建数据集"""
    print(f"\n正在加载数据集: {args.data_dir}")

    # 检查数据目录
    if not os.path.exists(args.data_dir):
        raise FileNotFoundError(f"数据目录不存在: {args.data_dir}")

    # 创建数据加载器
    train_loader = get_dataloader(
        data_dir=args.data_dir,
        batch_size=args.batch_size,
        num_points=args.num_points,
        num_workers=args.num_workers,
        shuffle=True,
        split='train'
    )

    test_loader = get_dataloader(
        data_dir=args.data_dir,
        batch_size=args.batch_size,
        num_points=args.num_points,
        num_workers=args.num_workers,
        shuffle=False,
        split='test'
    )

    print(f"训练集: {len(train_loader.dataset)} 样本, {len(train_loader)} 批次")
    print(f"测试集: {len(test_loader.dataset)} 样本, {len(test_loader)} 批次")
    print(f"类别数: {len(train_loader.dataset.shape_names)}")

    return train_loader, test_loader


def create_model(args):
    """创建模型"""
    print(f"\n创建RDGCNN模型...")

    model = RDGCNN_Classification(
        num_classes=args.num_classes,
        k=args.k,
        rank=args.rank,
        dropout_rate=args.dropout
    )

    # 打印模型信息
    param_info = model.get_parameter_info()
    print(f"模型创建完成:")
    print(f"  总参数: {param_info['total_params']:,}")
    print(f"  可训练参数: {param_info['trainable_params']:,}")
    print(f"  冻结参数: {param_info['frozen_params']:,}")
    print(f"  参数减少比例: {param_info['reduction_ratio']:.1f}%")

    return model, param_info


def create_training_config(args):
    """创建训练配置"""
    config = DEFAULT_CONFIG.copy()

    # 更新配置
    config.update({
        'optimizer': args.optimizer,
        'learning_rate': args.learning_rate,
        'weight_decay': args.weight_decay,
        'scheduler': 'none' if args.scheduler == 'none' else args.scheduler,
        'step_size': args.step_size,
        'gamma': args.gamma,
        'epochs': args.epochs,
        'print_freq': args.print_freq,
        'save_freq': args.save_freq,
        'k': args.k,
        'rank': args.rank,
        'dropout': args.dropout,
        'num_classes': args.num_classes
    })

    return config


def training_callback(visualizer, epoch, metrics):
    """训练回调函数"""
    if visualizer and hasattr(visualizer, 'update_real_time_plot'):
        # 构造历史数据用于可视化
        history = {
            'epochs': list(range(1, epoch + 1)),
            'train_losses': metrics.get('train_losses', []),
            'test_losses': metrics.get('test_losses', []),
            'train_accs': metrics.get('train_accs', []),
            'test_accs': metrics.get('test_accs', [])
        }
        visualizer.update_real_time_plot(history)


def evaluate_model(trainer, test_loader, visualizer=None, save_detailed=True):
    """评估模型并生成详细分析"""
    print("\n" + "=" * 60)
    print("开始详细评估...")
    print("=" * 60)

    # 基本评估
    results = trainer.evaluate()

    if save_detailed:
        # 详细预测分析
        trainer.model.eval()
        all_preds = []
        all_labels = []

        with torch.no_grad():
            for points, labels in test_loader:
                points = points.to(trainer.device).transpose(2, 1)
                labels = labels.to(trainer.device)

                logits = trainer.model(points)
                preds = logits.max(1)[1]

                all_preds.extend(preds.cpu().numpy())
                all_labels.extend(labels.cpu().numpy())

        all_preds = np.array(all_preds)
        all_labels = np.array(all_labels)

        # 生成可视化
        if visualizer:
            class_names = test_loader.dataset.shape_names

            # 保存混淆矩阵
            visualizer.plot_confusion_matrix(all_labels, all_preds, class_names)

            # 保存类别准确率
            visualizer.plot_class_accuracies(results['class_accuracies'], class_names)

            # 生成训练报告
            model_info = trainer.model.get_parameter_info() if hasattr(trainer.model, 'get_parameter_info') else {}
            visualizer.create_training_report(trainer.history, model_info, trainer.config)

    return results


def main():
    """主函数"""
    # 解析参数
    args = parse_args()

    print("=" * 70)
    print("RDGCNN ModelNet40 训练 - 模块化版本")
    print("=" * 70)

    # 打印配置
    print("\n训练配置:")
    for arg in vars(args):
        print(f"  {arg}: {getattr(args, arg)}")

    try:
        # 设置实验环境
        exp_dir, checkpoints_dir, results_dir, logs_dir = setup_experiment(args)

        # 创建数据集
        train_loader, test_loader = create_datasets(args)

        # 创建模型
        model, model_info = create_model(args)

        # 创建训练配置
        config = create_training_config(args)

        # 创建训练器
        trainer = create_trainer(
            model=model,
            train_loader=train_loader,
            test_loader=test_loader,
            config=config,
            save_dir=checkpoints_dir,
            device=args.device
        )

        # 创建可视化器
        visualizer = None
        if not args.disable_vis:
            visualizer = create_visualizer(
                save_dir=results_dir,
                enable_real_time=args.enable_real_time_vis
            )

        # 从检查点恢复
        if args.resume:
            print(f"\n从检查点恢复: {args.resume}")
            trainer.load_checkpoint(args.resume)

        # 仅评估模式
        if args.eval_only:
            if not args.resume:
                print("警告: 评估模式需要指定检查点 (--resume)")
                sys.exit(1)

            evaluate_model(trainer, test_loader, visualizer)
            print("评估完成!")
            return

        # 定义回调函数
        def callback(epoch, metrics):
            if visualizer and visualizer.real_time_enabled:
                visualizer.update_real_time_plot(trainer.history)

        # 开始训练
        print(f"\n开始训练 {args.epochs} 个epoch...")
        history = trainer.train(epochs=args.epochs, callback=callback)

        # 保存训练历史
        trainer.save_history()

        # 最终评估
        print(f"\n训练完成! 开始最终评估...")
        results = evaluate_model(trainer, test_loader, visualizer)

        # 生成最终可视化
        if visualizer:
            visualizer.plot_training_history(history)
            if visualizer.real_time_enabled:
                visualizer.disable_real_time_plotting()

        # 打印总结
        print(f"\n" + "=" * 70)
        print("训练总结")
        print("=" * 70)
        print(f"最佳测试准确率: {history['best_acc']:.4f} ({history['best_acc'] * 100:.2f}%)")
        print(f"最佳epoch: {history['best_epoch']}")
        print(f"总训练epoch: {len(history['epochs'])}")
        print(f"实验目录: {os.path.abspath(exp_dir)}")
        print(f"检查点目录: {os.path.abspath(checkpoints_dir)}")
        print(f"结果目录: {os.path.abspath(results_dir)}")
        print("=" * 70)

    except KeyboardInterrupt:
        print("\n训练被用户中断")
        if 'visualizer' in locals() and visualizer and visualizer.real_time_enabled:
            visualizer.disable_real_time_plotting()
        sys.exit(0)

    except Exception as e:
        print(f"\n训练出错: {e}")
        import traceback
        traceback.print_exc()
        if 'visualizer' in locals() and visualizer and visualizer.real_time_enabled:
            visualizer.disable_real_time_plotting()
        sys.exit(1)


if __name__ == '__main__':
    main()