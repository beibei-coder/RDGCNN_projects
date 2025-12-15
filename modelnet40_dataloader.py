"""
author:zhengwenzhe
time:2025/09
"""
"""
ModelNet40 数据加载器
支持数据增强、归一化等功能
"""

import os
import h5py
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader


class ModelNet40Dataset(Dataset):
    """ModelNet40 点云数据集"""

    def __init__(self, data_dir, split='train', num_points=1024,
                 normalize=True, data_augmentation=True):
        """
        Args:
            data_dir: 数据集目录路径
            split: 'train' 或 'test'
            num_points: 每个点云的采样点数
            normalize: 是否归一化点云
            data_augmentation: 是否使用数据增强（仅训练时）
        """
        self.data_dir = data_dir
        self.split = split
        self.num_points = num_points
        self.normalize = normalize
        self.data_augmentation = data_augmentation and (split == 'train')

        # 加载类别名称
        self.shape_names = self._load_shape_names()

        # 加载所有数据
        self.points, self.labels = self._load_data()

        print(f"加载 {split} 数据集: {len(self.points)} 个样本, "
              f"{len(self.shape_names)} 个类别")

    def _load_shape_names(self):
        """加载类别名称"""
        shape_names_file = os.path.join(self.data_dir, 'shape_names.txt')
        with open(shape_names_file, 'r') as f:
            shape_names = [line.strip() for line in f.readlines()]
        return shape_names

    def _load_data(self):
        """加载所有 H5 文件"""
        all_points = []
        all_labels = []

        # 获取文件列表
        if self.split == 'train':
            file_list = os.path.join(self.data_dir, 'train_files.txt')
        else:
            file_list = os.path.join(self.data_dir, 'test_files.txt')

        with open(file_list, 'r') as f:
            h5_files = [line.strip() for line in f.readlines()]

        # 加载每个 H5 文件
        for h5_file in h5_files:
            # 处理文件路径（可能是相对路径）
            if not os.path.isabs(h5_file):
                h5_file = os.path.basename(h5_file)
            h5_path = os.path.join(self.data_dir, h5_file)

            with h5py.File(h5_path, 'r') as f:
                points = f['data'][:]  # (N, 2048, 3)
                labels = f['label'][:]  # (N,)

                all_points.append(points)
                all_labels.append(labels)

        # 合并所有数据
        all_points = np.concatenate(all_points, axis=0)
        all_labels = np.concatenate(all_labels, axis=0).squeeze()

        return all_points, all_labels

    def _normalize_pointcloud(self, points):
        """归一化点云到单位球"""
        centroid = np.mean(points, axis=0)
        points = points - centroid
        max_dist = np.max(np.sqrt(np.sum(points ** 2, axis=1)))
        points = points / max_dist
        return points

    def _random_point_dropout(self, points, max_dropout_ratio=0.875):
        """随机丢弃部分点"""
        dropout_ratio = np.random.random() * max_dropout_ratio
        drop_idx = np.where(np.random.random(points.shape[0]) <= dropout_ratio)[0]
        if len(drop_idx) > 0:
            points[drop_idx, :] = points[0, :]  # 用第一个点填充
        return points

    def _random_scale_pointcloud(self, points, scale_low=0.8, scale_high=1.25):
        """随机缩放点云"""
        scale = np.random.uniform(scale_low, scale_high)
        points = points * scale
        return points

    def _random_shift_pointcloud(self, points, shift_range=0.1):
        """随机平移点云"""
        shift = np.random.uniform(-shift_range, shift_range, (1, 3))
        points = points + shift
        return points

    def _rotate_pointcloud(self, points):
        """随机旋转点云（绕Z轴）"""
        rotation_angle = np.random.uniform() * 2 * np.pi
        cosval = np.cos(rotation_angle)
        sinval = np.sin(rotation_angle)
        rotation_matrix = np.array([[cosval, sinval, 0],
                                    [-sinval, cosval, 0],
                                    [0, 0, 1]])
        points = points @ rotation_matrix
        return points

    def _jitter_pointcloud(self, points, sigma=0.01, clip=0.05):
        """添加随机噪声"""
        noise = np.clip(sigma * np.random.randn(*points.shape), -clip, clip)
        points = points + noise
        return points

    def __len__(self):
        return len(self.points)

    def __getitem__(self, idx):
        # 获取点云和标签
        points = self.points[idx].copy()
        label = self.labels[idx]

        # 随机采样到指定点数
        if points.shape[0] >= self.num_points:
            choice = np.random.choice(points.shape[0], self.num_points, replace=False)
        else:
            choice = np.random.choice(points.shape[0], self.num_points, replace=True)
        points = points[choice, :]

        # 归一化
        if self.normalize:
            points = self._normalize_pointcloud(points)

        # 数据增强（仅训练时）
        if self.data_augmentation:
            points = self._rotate_pointcloud(points)
            points = self._jitter_pointcloud(points)
            points = self._random_scale_pointcloud(points)
            points = self._random_shift_pointcloud(points)

        # 转换为 PyTorch 张量
        points = torch.from_numpy(points).float()
        label = torch.from_numpy(np.array(label)).long()

        return points, label


def get_dataloader(data_dir, batch_size=32, num_points=1024,
                   num_workers=4, shuffle=True, split='train'):
    """
    创建数据加载器

    Args:
        data_dir: 数据集目录
        batch_size: 批次大小
        num_points: 每个点云的点数
        num_workers: 数据加载线程数
        shuffle: 是否打乱数据
        split: 'train' 或 'test'

    Returns:
        DataLoader
    """
    dataset = ModelNet40Dataset(
        data_dir=data_dir,
        split=split,
        num_points=num_points,
        normalize=True,
        data_augmentation=(split == 'train')
    )

    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=True if split == 'train' else False
    )

    return dataloader


# ============ 使用示例 ============
if __name__ == '__main__':
    # 数据集路径（请修改为您的实际路径）
    DATA_DIR = './modelnet40_ply_hdf5_2048'

    # 创建训练和测试数据加载器
    train_loader = get_dataloader(
        data_dir=DATA_DIR,
        batch_size=32,
        num_points=1024,
        num_workers=4,
        shuffle=True,
        split='train'
    )

    test_loader = get_dataloader(
        data_dir=DATA_DIR,
        batch_size=32,
        num_points=1024,
        num_workers=4,
        shuffle=False,
        split='test'
    )

    # 测试数据加载
    print("\n" + "=" * 50)
    print("测试数据加载")
    print("=" * 50)

    for batch_idx, (points, labels) in enumerate(train_loader):
        print(f"\nBatch {batch_idx + 1}:")
        print(f"  点云形状: {points.shape}")  # (batch_size, num_points, 3)
        print(f"  标签形状: {labels.shape}")  # (batch_size,)
        print(f"  点云范围: [{points.min():.3f}, {points.max():.3f}]")
        print(f"  标签范围: [{labels.min()}, {labels.max()}]")

        # 只显示前3个批次
        if batch_idx >= 2:
            break

    print(f"\n训练集总批次数: {len(train_loader)}")
    print(f"测试集总批次数: {len(test_loader)}")

    # 显示类别信息
    dataset = train_loader.dataset
    print(f"\n类别数量: {len(dataset.shape_names)}")
    print(f"类别名称前10个: {dataset.shape_names[:10]}")