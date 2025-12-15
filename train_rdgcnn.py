"""
RDGCNN 训练器模块
分离训练逻辑，提供清晰的训练接口
修改版：支持连续 Epoch 计数，完美适配断点续训
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import numpy as np
import time
import os
from typing import Dict, Tuple, Optional, Callable


class RDGCNNTrainer:
    """RDGCNN训练器 - 管理训练过程"""

    def __init__(self,
                 model: nn.Module,
                 train_loader: DataLoader,
                 test_loader: DataLoader,
                 config: Dict,
                 save_dir: str = './checkpoints',
                 device: str = 'auto'):
        """
        Args:
            model: RDGCNN模型
            train_loader: 训练数据加载器
            test_loader: 测试数据加载器
            config: 训练配置字典
            save_dir: 模型保存目录
            device: 计算设备
        """
        self.model = model
        self.train_loader = train_loader
        self.test_loader = test_loader
        self.config = config
        self.save_dir = save_dir

        # 设备设置
        if device == 'auto':
            self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        else:
            self.device = torch.device(device)

        self.model = self.model.to(self.device)

        # 创建保存目录
        os.makedirs(save_dir, exist_ok=True)

        # 训练组件初始化
        self._setup_training_components()

        # 训练历史
        self.history = {
            'train_losses': [],
            'test_losses': [],
            'train_accs': [],
            'test_accs': [],
            'epochs': [],
            'best_acc': 0.0,
            'best_epoch': 0
        }

        print(f"训练器初始化完成，使用设备: {self.device}")
        self._print_model_info()

    def _setup_training_components(self):
        """设置训练组件"""
        # 优化器 - 只训练可训练参数
        trainable_params = filter(lambda p: p.requires_grad, self.model.parameters())

        if self.config['optimizer'] == 'adam':
            self.optimizer = optim.Adam(
                trainable_params,
                lr=self.config['learning_rate'],
                weight_decay=self.config['weight_decay']
            )
        elif self.config['optimizer'] == 'sgd':
            self.optimizer = optim.SGD(
                trainable_params,
                lr=self.config['learning_rate'],
                momentum=self.config['momentum'],
                weight_decay=self.config['weight_decay']
            )
        else:
            raise ValueError(f"不支持的优化器: {self.config['optimizer']}")

        # 学习率调度器
        if self.config['scheduler'] == 'step':
            self.scheduler = optim.lr_scheduler.StepLR(
                self.optimizer,
                step_size=self.config['step_size'],
                gamma=self.config['gamma']
            )
        elif self.config['scheduler'] == 'cosine':
            self.scheduler = optim.lr_scheduler.CosineAnnealingLR(
                self.optimizer,
                T_max=self.config['epochs'],
                eta_min=0.001
            )
        else:
            self.scheduler = None

        # 损失函数
        self.criterion = nn.CrossEntropyLoss()

    def _print_model_info(self):
        """打印模型信息"""
        if hasattr(self.model, 'get_parameter_info'):
            param_info = self.model.get_parameter_info()
            print(f"模型参数统计:")
            print(f"  总参数: {param_info['total_params']:,}")
            print(f"  可训练参数: {param_info['trainable_params']:,}")
            print(f"  冻结参数: {param_info['frozen_params']:,}")
            print(f"  参数减少比例: {param_info['reduction_ratio']:.1f}%")

    def train_epoch(self) -> Tuple[float, float]:
        """训练一个epoch"""
        self.model.train()

        total_loss = 0.0
        correct = 0
        total = 0

        for batch_idx, (points, labels) in enumerate(self.train_loader):
            points, labels = points.to(self.device), labels.to(self.device)
            points = points.transpose(2, 1)  # (B, 3, N) -> (B, N, 3) -> (B, 3, N)

            self.optimizer.zero_grad()

            # 前向传播
            logits = self.model(points)
            loss = self.criterion(logits, labels)

            # 反向传播
            loss.backward()
            self.optimizer.step()

            # 统计
            total_loss += loss.item()
            pred = logits.max(1)[1]
            correct += pred.eq(labels).sum().item()
            total += labels.size(0)

            # 打印进度
            if batch_idx % self.config.get('print_freq', 20) == 0:
                print(f'    Batch {batch_idx:3d}/{len(self.train_loader)}: '
                      f'Loss={loss.item():.6f}, Acc={100.*correct/total:.2f}%')

        avg_loss = total_loss / len(self.train_loader)
        accuracy = 100. * correct / total

        return avg_loss, accuracy

    def test_epoch(self) -> Tuple[float, float]:
        """测试一个epoch"""
        self.model.eval()

        total_loss = 0.0
        correct = 0
        total = 0

        with torch.no_grad():
            for points, labels in self.test_loader:
                points, labels = points.to(self.device), labels.to(self.device)
                points = points.transpose(2, 1)  # (B, 3, N)

                logits = self.model(points)
                loss = self.criterion(logits, labels)

                total_loss += loss.item()
                pred = logits.max(1)[1]
                correct += pred.eq(labels).sum().item()
                total += labels.size(0)

        avg_loss = total_loss / len(self.test_loader)
        accuracy = 100. * correct / total

        return avg_loss, accuracy

    def train(self,
              epochs: Optional[int] = None,
              callback: Optional[Callable] = None) -> Dict:
        """
        训练模型
        修改注：支持自动识别历史 Epoch，实现连续训练。

        Args:
            epochs: 新增的训练轮数 (例如: 输入 50 表示在现有基础上再练 50 轮)
            callback: 每个epoch后的回调函数，接收(epoch, metrics)参数

        Returns:
            training_history: 训练历史字典
        """
        if epochs is None:
            epochs = self.config['epochs']

        # === 修改开始：自动检测起始 Epoch ===
        start_epoch = 1
        # 检查是否有历史记录
        if self.history.get('epochs') and len(self.history['epochs']) > 0:
            start_epoch = self.history['epochs'][-1] + 1
            print(f"检测到已有训练历史 (Epoch 1 -> {start_epoch-1})")
            print(f"将从 Epoch {start_epoch} 继续训练")

        # 计算结束 Epoch
        end_epoch = start_epoch + epochs
        # === 修改结束 ===

        print(f"\n开始训练 {epochs} 个epoch (总进度: Epoch {start_epoch} -> {end_epoch - 1})...")
        print("=" * 70)

        start_time = time.time()

        # 修改循环范围：使用计算出的 start 和 end
        for epoch in range(start_epoch, end_epoch):
            epoch_start_time = time.time()

            print(f'\n📊 Epoch {epoch}/{end_epoch - 1}')
            if self.scheduler:
                current_lr = self.scheduler.get_last_lr()[0]
                print(f'   学习率: {current_lr:.6f}')

            # 训练
            print('  🚀 训练中...')
            train_loss, train_acc = self.train_epoch()

            # 测试
            print('  🧪 测试中...')
            test_loss, test_acc = self.test_epoch()

            # 更新学习率
            if self.scheduler:
                self.scheduler.step()

            # 计算时间
            epoch_time = time.time() - epoch_start_time

            # 更新历史
            self.history['epochs'].append(epoch)
            self.history['train_losses'].append(train_loss)
            self.history['test_losses'].append(test_loss)
            self.history['train_accs'].append(train_acc)
            self.history['test_accs'].append(test_acc)

            # 检查最佳模型
            is_best = test_acc > self.history['best_acc']
            if is_best:
                self.history['best_acc'] = test_acc
                self.history['best_epoch'] = epoch

            # 打印结果
            print(f'  📈 结果: Train Loss={train_loss:.6f}, Train Acc={train_acc:6.2f}% | '
                  f'Test Loss={test_loss:.6f}, Test Acc={test_acc:6.2f}% | '
                  f'时间={epoch_time:.1f}s')

            if is_best:
                print(f'  ✨ 新的最佳测试准确率: {test_acc:.2f}%')

            # 保存模型
            self._save_checkpoint(epoch, is_best)

            # 回调函数
            if callback:
                metrics = {
                    'epoch': epoch,
                    'train_loss': train_loss,
                    'test_loss': test_loss,
                    'train_acc': train_acc,
                    'test_acc': test_acc,
                    'is_best': is_best
                }
                callback(epoch, metrics)

        # 训练完成
        total_time = time.time() - start_time
        print("\n" + "=" * 70)
        print("🎉 训练完成!")
        print(f"本次训练时间: {total_time/3600:.2f} 小时")
        print(f"当前总 Epoch: {len(self.history['epochs'])}")
        print(f"历史最佳测试准确率: {self.history['best_acc']:.2f}% (Epoch {self.history['best_epoch']})")
        print(f"模型保存在: {self.save_dir}")

        return self.history

    def _save_checkpoint(self, epoch: int, is_best: bool = False):
        """保存检查点"""
        checkpoint = {
            'epoch': epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': self.scheduler.state_dict() if self.scheduler else None,
            'history': self.history,
            'config': self.config
        }

        # 保存最新检查点
        torch.save(checkpoint, os.path.join(self.save_dir, 'latest_checkpoint.pth'))

        # 保存最佳模型
        if is_best:
            torch.save(checkpoint, os.path.join(self.save_dir, 'best_checkpoint.pth'))

        # 定期保存
        if epoch % self.config.get('save_freq', 20) == 0:
            torch.save(checkpoint, os.path.join(self.save_dir, f'checkpoint_epoch_{epoch}.pth'))

    def load_checkpoint(self, checkpoint_path: str, load_optimizer: bool = True):
        """加载检查点"""
        print(f"加载检查点: {checkpoint_path}")

        checkpoint = torch.load(checkpoint_path, map_location=self.device)

        # 加载模型
        self.model.load_state_dict(checkpoint['model_state_dict'])

        # 加载优化器
        if load_optimizer and 'optimizer_state_dict' in checkpoint:
            self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])

        # 加载调度器
        if load_optimizer and self.scheduler and 'scheduler_state_dict' in checkpoint:
            self.scheduler.load_state_dict(checkpoint['scheduler_state_dict'])

        # 加载历史
        if 'history' in checkpoint:
            self.history = checkpoint['history']

        print(f"成功加载检查点 (Epoch: {checkpoint.get('epoch', 'Unknown')})")

        return checkpoint

    def save_history(self, save_path: Optional[str] = None):
        """保存训练历史"""
        if save_path is None:
            save_path = os.path.join(self.save_dir, 'training_history.npz')

        np.savez(save_path, **self.history)
        print(f"训练历史已保存到: {save_path}")

    def evaluate(self) -> Dict[str, float]:
        """评估模型性能"""
        print("评估模型性能...")

        self.model.eval()
        correct = 0
        total = 0
        class_correct = {}
        class_total = {}

        with torch.no_grad():
            for points, labels in self.test_loader:
                points, labels = points.to(self.device), labels.to(self.device)
                points = points.transpose(2, 1)

                logits = self.model(points)
                pred = logits.max(1)[1]

                total += labels.size(0)
                correct += pred.eq(labels).sum().item()

                # 按类别统计
                for i in range(labels.size(0)):
                    label = labels[i].item()
                    class_total[label] = class_total.get(label, 0) + 1
                    if pred[i].eq(labels[i]):
                        class_correct[label] = class_correct.get(label, 0) + 1

        overall_acc = correct / total

        # 计算每类准确率
        class_accs = {}
        for label in class_total:
            class_accs[label] = class_correct.get(label, 0) / class_total[label]

        mean_class_acc = np.mean(list(class_accs.values()))

        results = {
            'overall_accuracy': overall_acc,
            'mean_class_accuracy': mean_class_acc,
            'class_accuracies': class_accs
        }

        print(f"整体准确率: {overall_acc:.4f} ({overall_acc*100:.2f}%)")
        print(f"平均类别准确率: {mean_class_acc:.4f} ({mean_class_acc*100:.2f}%)")

        return results


# 默认训练配置
DEFAULT_CONFIG = {
    # 优化器设置
    'optimizer': 'sgd',  # 'adam' or 'sgd'
    'learning_rate': 0.1,
    'weight_decay': 1e-4,
    'momentum': 0.9,  # 仅用于SGD

    # 学习率调度
    'scheduler': 'cosine',  # 'step', 'cosine', None
    'step_size': 20,
    'gamma': 0.5,

    # 训练设置
    'epochs': 100,
    'print_freq': 10,
    'save_freq': 20,

    # 模型设置
    'k': 20,
    'rank': 12,
    'dropout': 0.5,
    'num_classes': 40
}


def create_trainer(model, train_loader, test_loader,
                  config=None, save_dir='./checkpoints', device='auto'):
    """创建训练器的便捷函数"""
    if config is None:
        config = DEFAULT_CONFIG.copy()

    return RDGCNNTrainer(
        model=model,
        train_loader=train_loader,
        test_loader=test_loader,
        config=config,
        save_dir=save_dir,
        device=device
    )