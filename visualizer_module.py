"""
author:zhengwenzhe
time:2025/09
"""
"""
RDGCNN 可视化器模块
实时训练可视化和结果分析
"""

import matplotlib.pyplot as plt
import matplotlib.style as style
import numpy as np
import os
from typing import Dict, List, Optional, Tuple
import seaborn as sns
from sklearn.metrics import confusion_matrix
import pandas as pd


class RDGCNNVisualizer:
    """RDGCNN可视化器 - 处理所有可视化任务"""

    def __init__(self, save_dir: str = './results', style_name: str = 'seaborn-v0_8'):
        """
        Args:
            save_dir: 图像保存目录
            style_name: matplotlib样式
        """
        self.save_dir = save_dir
        os.makedirs(save_dir, exist_ok=True)

        # 设置绘图样式
        try:
            plt.style.use(style_name)
        except:
            plt.style.use('default')

        # 设置中文字体支持
        plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans']
        plt.rcParams['axes.unicode_minus'] = False

        # 颜色配置
        self.colors = {
            'train': '#1f77b4',
            'test': '#ff7f0e',
            'best': '#2ca02c',
            'grid': '#cccccc'
        }

        # 实时绘图设置
        self.real_time_enabled = False
        self.fig = None
        self.axes = None

        print(f"可视化器初始化完成，图像保存到: {os.path.abspath(save_dir)}")

    def enable_real_time_plotting(self):
        """启用实时绘图"""
        plt.ion()  # 开启交互模式
        self.real_time_enabled = True

        # 创建实时绘图窗口
        self.fig, self.axes = plt.subplots(1, 2, figsize=(15, 6))
        self.fig.suptitle('RDGCNN Training Progress', fontsize=16, fontweight='bold')

        print("实时可视化已启用")

    def disable_real_time_plotting(self):
        """禁用实时绘图"""
        if self.real_time_enabled:
            plt.ioff()
            plt.close(self.fig)
            self.real_time_enabled = False
            self.fig = None
            self.axes = None

        print("实时可视化已禁用")

    def update_real_time_plot(self, history: Dict):
        """更新实时绘图"""
        if not self.real_time_enabled or self.fig is None:
            return

        epochs = history.get('epochs', [])
        if len(epochs) == 0:
            return

        train_losses = history.get('train_losses', [])
        test_losses = history.get('test_losses', [])
        train_accs = history.get('train_accs', [])
        test_accs = history.get('test_accs', [])

        # 清空之前的绘图
        for ax in self.axes:
            ax.clear()

        # 绘制损失曲线
        if len(train_losses) > 0:
            self.axes[0].plot(epochs, train_losses, '-o', linewidth=2, markersize=4,
                              label='Train Loss', color=self.colors['train'])
            self.axes[0].plot(epochs, test_losses, '-s', linewidth=2, markersize=4,
                              label='Test Loss', color=self.colors['test'])

        self.axes[0].set_title('Loss Curves', fontsize=14, fontweight='bold')
        self.axes[0].set_xlabel('Epoch', fontsize=12)
        self.axes[0].set_ylabel('Loss', fontsize=12)
        self.axes[0].legend(fontsize=10)
        self.axes[0].grid(True, alpha=0.3, color=self.colors['grid'])

        # 绘制准确率曲线
        if len(train_accs) > 0:
            self.axes[1].plot(epochs, train_accs, '-o', linewidth=2, markersize=4,
                              label='Train Acc', color=self.colors['train'])
            self.axes[1].plot(epochs, test_accs, '-s', linewidth=2, markersize=4,
                              label='Test Acc', color=self.colors['test'])

            # 标记最佳点
            best_acc = max(test_accs)
            best_epoch_idx = test_accs.index(best_acc)
            best_epoch = epochs[best_epoch_idx]
            self.axes[1].scatter([best_epoch], [best_acc], color=self.colors['best'],
                                 s=100, marker='*', zorder=5, label=f'Best: {best_acc:.2f}%')

        self.axes[1].set_title('Accuracy Curves', fontsize=14, fontweight='bold')
        self.axes[1].set_xlabel('Epoch', fontsize=12)
        self.axes[1].set_ylabel('Accuracy (%)', fontsize=12)
        self.axes[1].legend(fontsize=10)
        self.axes[1].grid(True, alpha=0.3, color=self.colors['grid'])

        # 设置y轴范围
        if len(test_accs) > 0:
            max_acc = max(max(train_accs), max(test_accs))
            self.axes[1].set_ylim(0, min(100, max_acc + 5))

        plt.tight_layout()
        plt.pause(0.01)  # 实时更新

        # 保存当前图像
        self.fig.savefig(os.path.join(self.save_dir, 'real_time_training_curves.png'),
                         dpi=150, bbox_inches='tight')

    def plot_training_history(self, history: Dict, save_name: str = 'training_history.png') -> str:
        """绘制完整训练历史"""
        epochs = history.get('epochs', [])
        if len(epochs) == 0:
            print("警告: 没有训练历史数据")
            return ""

        # 创建子图
        fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(15, 12))
        fig.suptitle('RDGCNN Training History Analysis', fontsize=16, fontweight='bold')

        train_losses = history.get('train_losses', [])
        test_losses = history.get('test_losses', [])
        train_accs = history.get('train_accs', [])
        test_accs = history.get('test_accs', [])

        # 1. 损失曲线
        ax1.plot(epochs, train_losses, 'b-', linewidth=2, label='Train Loss', alpha=0.8)
        ax1.plot(epochs, test_losses, 'r-', linewidth=2, label='Test Loss', alpha=0.8)
        ax1.set_title('Training and Validation Loss', fontsize=14, fontweight='bold')
        ax1.set_xlabel('Epoch')
        ax1.set_ylabel('Loss')
        ax1.legend()
        ax1.grid(True, alpha=0.3)

        # 2. 准确率曲线
        ax2.plot(epochs, train_accs, 'b-', linewidth=2, label='Train Accuracy', alpha=0.8)
        ax2.plot(epochs, test_accs, 'r-', linewidth=2, label='Test Accuracy', alpha=0.8)

        # 标记最佳点
        if test_accs:
            best_acc = max(test_accs)
            best_epoch_idx = test_accs.index(best_acc)
            best_epoch = epochs[best_epoch_idx]
            ax2.scatter([best_epoch], [best_acc], color='gold', s=100, marker='*',
                        zorder=5, label=f'Best: {best_acc:.2f}%')

        ax2.set_title('Training and Validation Accuracy', fontsize=14, fontweight='bold')
        ax2.set_xlabel('Epoch')
        ax2.set_ylabel('Accuracy (%)')
        ax2.legend()
        ax2.grid(True, alpha=0.3)

        # 3. 损失差异（过拟合检测）
        if len(train_losses) > 0 and len(test_losses) > 0:
            loss_diff = np.array(test_losses) - np.array(train_losses)
            ax3.plot(epochs, loss_diff, 'g-', linewidth=2, alpha=0.7)
            ax3.axhline(y=0, color='black', linestyle='--', alpha=0.5)
            ax3.set_title('Overfitting Analysis (Test - Train Loss)', fontsize=14, fontweight='bold')
            ax3.set_xlabel('Epoch')
            ax3.set_ylabel('Loss Difference')
            ax3.grid(True, alpha=0.3)

        # 4. 学习曲线平滑度
        if len(test_accs) > 10:
            window = min(10, len(test_accs) // 5)
            smoothed_acc = pd.Series(test_accs).rolling(window=window, center=True).mean()
            ax4.plot(epochs, test_accs, 'lightblue', alpha=0.5, label='Raw Test Acc')
            ax4.plot(epochs, smoothed_acc, 'navy', linewidth=2, label=f'Smoothed (window={window})')
            ax4.set_title('Learning Curve Smoothness', fontsize=14, fontweight='bold')
            ax4.set_xlabel('Epoch')
            ax4.set_ylabel('Test Accuracy (%)')
            ax4.legend()
            ax4.grid(True, alpha=0.3)

        plt.tight_layout()

        save_path = os.path.join(self.save_dir, save_name)
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close(fig)

        print(f"训练历史图表已保存: {save_path}")
        return save_path

    def plot_confusion_matrix(self, y_true: np.ndarray, y_pred: np.ndarray,
                              class_names: List[str],
                              save_name: str = 'confusion_matrix.png') -> str:
        """绘制混淆矩阵"""
        cm = confusion_matrix(y_true, y_pred)
        cm_normalized = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(20, 8))
        fig.suptitle('RDGCNN Confusion Matrix Analysis', fontsize=16, fontweight='bold')

        # 原始计数
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax1,
                    xticklabels=class_names, yticklabels=class_names)
        ax1.set_title('Confusion Matrix (Counts)')
        ax1.set_xlabel('Predicted')
        ax1.set_ylabel('Actual')

        # 归一化
        sns.heatmap(cm_normalized, annot=True, fmt='.2f', cmap='Blues', ax=ax2,
                    xticklabels=class_names, yticklabels=class_names)
        ax2.set_title('Confusion Matrix (Normalized)')
        ax2.set_xlabel('Predicted')
        ax2.set_ylabel('Actual')

        plt.tight_layout()

        save_path = os.path.join(self.save_dir, save_name)
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close(fig)

        print(f"混淆矩阵已保存: {save_path}")
        return save_path

    def plot_class_accuracies(self, class_accuracies: Dict[int, float],
                              class_names: List[str],
                              save_name: str = 'class_accuracies.png') -> str:
        """绘制各类别准确率"""
        # 准备数据
        labels = []
        accuracies = []
        for class_id, acc in class_accuracies.items():
            labels.append(class_names[class_id])
            accuracies.append(acc)

        # 按准确率排序
        sorted_data = sorted(zip(labels, accuracies), key=lambda x: x[1])
        labels, accuracies = zip(*sorted_data)

        # 创建条形图
        fig, ax = plt.subplots(figsize=(20, 10))

        colors = plt.cm.viridis(np.linspace(0, 1, len(labels)))
        bars = ax.barh(range(len(labels)), accuracies, color=colors, alpha=0.8)

        # 添加准确率标签
        for i, (bar, acc) in enumerate(zip(bars, accuracies)):
            ax.text(acc + 0.01, i, f'{acc:.3f}', va='center', fontweight='bold')

        # 添加平均线
        mean_acc = np.mean(accuracies)
        ax.axvline(x=mean_acc, color='red', linestyle='--', linewidth=2,
                   label=f'Mean Accuracy: {mean_acc:.3f}')

        ax.set_yticks(range(len(labels)))
        ax.set_yticklabels(labels, fontsize=10)
        ax.set_xlabel('Accuracy', fontsize=12)
        ax.set_title('Per-Class Accuracy - RDGCNN on ModelNet40', fontsize=16, fontweight='bold')
        ax.set_xlim(0, 1.05)
        ax.legend(fontsize=12)
        ax.grid(True, alpha=0.3, axis='x')

        plt.tight_layout()

        save_path = os.path.join(self.save_dir, save_name)
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close(fig)

        print(f"类别准确率图已保存: {save_path}")
        return save_path

    def plot_model_comparison(self, results: Dict[str, Dict],
                              save_name: str = 'model_comparison.png') -> str:
        """绘制模型对比图"""
        models = list(results.keys())
        metrics = ['accuracy', 'parameters', 'inference_time']

        fig, axes = plt.subplots(1, len(metrics), figsize=(15, 5))
        fig.suptitle('Model Comparison', fontsize=16, fontweight='bold')

        for i, metric in enumerate(metrics):
            values = [results[model].get(metric, 0) for model in models]

            bars = axes[i].bar(models, values, alpha=0.8,
                               color=plt.cm.Set3(np.linspace(0, 1, len(models))))

            # 添加数值标签
            for bar, value in zip(bars, values):
                height = bar.get_height()
                axes[i].text(bar.get_x() + bar.get_width() / 2., height,
                             f'{value:.2f}' if metric == 'accuracy' else f'{value:,}',
                             ha='center', va='bottom', fontweight='bold')

            axes[i].set_title(metric.replace('_', ' ').title())
            axes[i].set_ylabel(metric.replace('_', ' ').title())

            # 旋转x轴标签
            axes[i].tick_params(axis='x', rotation=45)

        plt.tight_layout()

        save_path = os.path.join(self.save_dir, save_name)
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close(fig)

        print(f"模型对比图已保存: {save_path}")
        return save_path

    def create_training_report(self, history: Dict, model_info: Dict,
                               config: Dict, save_name: str = 'training_report.txt') -> str:
        """创建训练报告"""
        report_lines = []

        # 标题
        report_lines.append("=" * 70)
        report_lines.append("RDGCNN TRAINING REPORT")
        report_lines.append("=" * 70)
        report_lines.append("")

        # 模型信息
        report_lines.append("MODEL INFORMATION:")
        report_lines.append("-" * 30)
        for key, value in model_info.items():
            report_lines.append(f"  {key}: {value:,}" if isinstance(value, int) else f"  {key}: {value}")
        report_lines.append("")

        # 训练配置
        report_lines.append("TRAINING CONFIGURATION:")
        report_lines.append("-" * 30)
        for key, value in config.items():
            report_lines.append(f"  {key}: {value}")
        report_lines.append("")

        # 训练结果
        if history.get('epochs'):
            report_lines.append("TRAINING RESULTS:")
            report_lines.append("-" * 30)

            final_train_acc = history['train_accs'][-1] if history.get('train_accs') else 0
            final_test_acc = history['test_accs'][-1] if history.get('test_accs') else 0
            best_test_acc = history.get('best_acc', 0)
            best_epoch = history.get('best_epoch', 0)

            report_lines.append(f"  Total Epochs: {len(history['epochs'])}")
            report_lines.append(f"  Final Train Accuracy: {final_train_acc:.4f} ({final_train_acc * 100:.2f}%)")
            report_lines.append(f"  Final Test Accuracy: {final_test_acc:.4f} ({final_test_acc * 100:.2f}%)")
            report_lines.append(f"  Best Test Accuracy: {best_test_acc:.4f} ({best_test_acc * 100:.2f}%)")
            report_lines.append(f"  Best Epoch: {best_epoch}")

            if history.get('train_losses') and history.get('test_losses'):
                final_train_loss = history['train_losses'][-1]
                final_test_loss = history['test_losses'][-1]
                report_lines.append(f"  Final Train Loss: {final_train_loss:.6f}")
                report_lines.append(f"  Final Test Loss: {final_test_loss:.6f}")

        report_lines.append("")
        report_lines.append("=" * 70)

        # 保存报告
        save_path = os.path.join(self.save_dir, save_name)
        with open(save_path, 'w', encoding='utf-8') as f:
            f.write('\n'.join(report_lines))

        print(f"训练报告已保存: {save_path}")
        return save_path

    def save_all_plots(self, history: Dict, class_names: Optional[List[str]] = None,
                       y_true: Optional[np.ndarray] = None,
                       y_pred: Optional[np.ndarray] = None,
                       class_accuracies: Optional[Dict] = None) -> List[str]:
        """保存所有图表"""
        saved_plots = []

        # 训练历史
        if history:
            saved_plots.append(self.plot_training_history(history))

        # 混淆矩阵
        if y_true is not None and y_pred is not None and class_names is not None:
            saved_plots.append(self.plot_confusion_matrix(y_true, y_pred, class_names))

        # 类别准确率
        if class_accuracies is not None and class_names is not None:
            saved_plots.append(self.plot_class_accuracies(class_accuracies, class_names))

        print(f"所有图表已保存到: {os.path.abspath(self.save_dir)}")
        return saved_plots


# 创建可视化器的便捷函数
def create_visualizer(save_dir: str = './results', enable_real_time: bool = True) -> RDGCNNVisualizer:
    """创建可视化器"""
    visualizer = RDGCNNVisualizer(save_dir=save_dir)

    if enable_real_time:
        visualizer.enable_real_time_plotting()

    return visualizer