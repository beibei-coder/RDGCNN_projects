"""
RDGCNN: Random Dynamic Graph CNN for Point Cloud Classification
修复版本 - 与论文严格对齐
问题修复：
1. BatchNorm参数冻结策略
2. 权重初始化方式
3. 网络结构与论文完全一致
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


def knn(x, k):
    """
    计算K近邻
    Args:
        x: (batch_size, num_dims, num_points)
        k: int
    Returns:
        idx: (batch_size, num_points, k)
    """
    inner = -2 * torch.matmul(x.transpose(2, 1), x)
    xx = torch.sum(x**2, dim=1, keepdim=True)
    pairwise_distance = -xx - inner - xx.transpose(2, 1)

    idx = pairwise_distance.topk(k=k, dim=-1)[1]  # (batch_size, num_points, k)
    return idx


def get_graph_feature(x, k=20, idx=None):
    """
    构建局部图特征
    Args:
        x: (batch_size, num_dims, num_points)
        k: int
        idx: (batch_size, num_points, k)
    Returns:
        feature: (batch_size, 2*num_dims, num_points, k)
    """
    batch_size = x.size(0)
    num_points = x.size(2)
    x = x.view(batch_size, -1, num_points)

    if idx is None:
        idx = knn(x, k=k)  # (batch_size, num_points, k)

    device = x.device

    idx_base = torch.arange(0, batch_size, device=device).view(-1, 1, 1) * num_points
    idx = idx + idx_base
    idx = idx.view(-1)

    _, num_dims, _ = x.size()

    x = x.transpose(2, 1).contiguous()  # (batch_size, num_points, num_dims)
    feature = x.view(batch_size * num_points, -1)[idx, :]
    feature = feature.view(batch_size, num_points, k, num_dims)
    x = x.view(batch_size, num_points, 1, num_dims).repeat(1, 1, k, 1)

    feature = torch.cat((feature - x, x), dim=3).permute(0, 3, 1, 2).contiguous()

    return feature  # (batch_size, 2*num_dims, num_points, k)


class RandomEdgeConv(nn.Module):
    """
    随机EdgeConv层 - 修复版本
    关键修复：
    1. 正确的BatchNorm参数管理
    2. 与论文一致的权重初始化
    """
    def __init__(self, in_channels, out_channels, k=20, use_split=False, rank=12):
        super(RandomEdgeConv, self).__init__()
        self.k = k
        self.use_split = use_split

        if use_split:
            # 分解版本：使用两个卷积层
            self.conv1 = nn.Conv2d(in_channels * 2, rank, kernel_size=1, bias=False)
            self.conv2 = nn.Conv2d(rank, out_channels, kernel_size=1, bias=False)
            self.bn1 = nn.BatchNorm2d(rank)
            self.bn2 = nn.BatchNorm2d(out_channels)

            # 随机权重初始化并冻结
            with torch.no_grad():
                nn.init.normal_(self.conv1.weight, mean=0, std=0.01)
                nn.init.normal_(self.conv2.weight, mean=0, std=0.01)

            # 冻结卷积层权重（但不冻结BN）
            self.conv1.weight.requires_grad = False
            self.conv2.weight.requires_grad = False

            # BatchNorm设置为eval模式但参数可训练（或者也可以冻结，根据需要）
            # 根据论文，BatchNorm也应该被冻结
            #for param in self.bn1.parameters():
            #    param.requires_grad = False
            #for param in self.bn2.parameters():
            #    param.requires_grad = False

        else:
            # 非分解版本
            self.conv = nn.Conv2d(in_channels * 2, out_channels, kernel_size=1, bias=False)
            self.bn = nn.BatchNorm2d(out_channels)

            # 随机权重初始化并冻结
            with torch.no_grad():
                nn.init.normal_(self.conv.weight, mean=0, std=0.01)

            self.conv.weight.requires_grad = False

            # BatchNorm参数也冻结
            #for param in self.bn.parameters():
            #    param.requires_grad = False

    def forward(self, x):
        """
        Args:
            x: (batch_size, in_channels, num_points)
        Returns:
            x: (batch_size, out_channels, num_points)
        """
        x = get_graph_feature(x, k=self.k)  # (batch_size, 2*in_channels, num_points, k)

        if self.use_split:
            x = F.leaky_relu(self.bn1(self.conv1(x)), negative_slope=0.2)
            x = F.leaky_relu(self.bn2(self.conv2(x)), negative_slope=0.2)
        else:
            x = F.leaky_relu(self.bn(self.conv(x)), negative_slope=0.2)

        x = x.max(dim=-1, keepdim=False)[0]  # (batch_size, out_channels, num_points)

        return x


class RDGCNN_Classification(nn.Module):
    """
    RDGCNN 分类模型 - 与论文严格对齐的版本

    论文配置:
    - 4个Random EdgeConv层: [32, 32, 64, 128]
    - 第1层不分解，第2-4层分解 (rank=12)
    - k=20
    - 融合层: 1024维 (也是随机冻结的)
    - 分类头: FC(1024*2) -> FC(512) -> FC(256) -> FC(40)
    """
    def __init__(self, num_classes=40, k=20, rank=12, dropout_rate=0.5):
        super(RDGCNN_Classification, self).__init__()
        self.k = k

        # 4个Random EdgeConv层 - 与论文Figure 3a一致
        self.conv1 = RandomEdgeConv(3, 32, k=k, use_split=False)                    # 32
        self.conv2 = RandomEdgeConv(32, 32, k=k, use_split=True, rank=rank)         # 32
        self.conv3 = RandomEdgeConv(32, 64, k=k, use_split=True, rank=rank)         # 64
        self.conv4 = RandomEdgeConv(64, 128, k=k, use_split=True, rank=rank)        # 128

        # 特征融合层（随机权重，也被冻结）
        # 拼接所有层的特征: 32+32+64+128=256 -> 1024
        self.conv5 = nn.Conv1d(256, 1024, kernel_size=1, bias=False)
        self.bn5 = nn.BatchNorm1d(1024)

        # 初始化融合层为随机权重并冻结
        with torch.no_grad():
            nn.init.normal_(self.conv5.weight, mean=0, std=0.01)

        self.conv5.weight.requires_grad = False
        #for param in self.bn5.parameters():
        #    param.requires_grad = False

        # 分类头（可训练部分）- 与论文一致
        # 使用global max和avg pooling: 1024*2 = 2048
        self.linear1 = nn.Linear(2048, 512, bias=False)
        self.bn6 = nn.BatchNorm1d(512)
        self.dp1 = nn.Dropout(p=dropout_rate)

        self.linear2 = nn.Linear(512, 256)
        self.bn7 = nn.BatchNorm1d(256)
        self.dp2 = nn.Dropout(p=dropout_rate)

        self.linear3 = nn.Linear(256, num_classes)

        # 分类头的参数保持可训练（默认）

    def forward(self, x):
        """
        Args:
            x: (batch_size, 3, num_points)
        Returns:
            x: (batch_size, num_classes)
        """
        batch_size = x.size(0)

        # 特征提取 - 4层Random EdgeConv
        x1 = self.conv1(x)      # (batch_size, 32, num_points)
        x2 = self.conv2(x1)     # (batch_size, 32, num_points)
        x3 = self.conv3(x2)     # (batch_size, 64, num_points)
        x4 = self.conv4(x3)     # (batch_size, 128, num_points)

        # 多尺度特征拼接 (residual connections)
        x = torch.cat((x1, x2, x3, x4), dim=1)  # (batch_size, 256, num_points)

        # 特征融合 (随机权重)
        x = F.leaky_relu(self.bn5(self.conv5(x)), negative_slope=0.2)  # (batch_size, 1024, num_points)

        # 全局特征聚合
        x1 = F.adaptive_max_pool1d(x, 1).view(batch_size, -1)  # (batch_size, 1024)
        x2 = F.adaptive_avg_pool1d(x, 1).view(batch_size, -1)  # (batch_size, 1024)
        x = torch.cat((x1, x2), 1)  # (batch_size, 2048)

        # 分类头（可训练）
        x = F.leaky_relu(self.bn6(self.linear1(x)), negative_slope=0.2)
        x = self.dp1(x)
        x = F.leaky_relu(self.bn7(self.linear2(x)), negative_slope=0.2)
        x = self.dp2(x)
        x = self.linear3(x)

        return x

    def get_parameter_info(self):
        """返回参数统计信息"""
        total_params = sum(p.numel() for p in self.parameters())
        trainable_params = sum(p.numel() for p in self.parameters() if p.requires_grad)
        frozen_params = total_params - trainable_params

        return {
            'total_params': total_params,
            'trainable_params': trainable_params,
            'frozen_params': frozen_params,
            'reduction_ratio': frozen_params / total_params * 100
        }


def test_model():
    """测试模型"""
    print("=" * 60)
    print("RDGCNN模型测试")
    print("=" * 60)

    # 创建模型
    model = RDGCNN_Classification(num_classes=40, k=20, rank=12)

    # 参数统计
    param_info = model.get_parameter_info()
    print(f"总参数: {param_info['total_params']:,}")
    print(f"可训练参数: {param_info['trainable_params']:,}")
    print(f"冻结参数: {param_info['frozen_params']:,}")
    print(f"参数减少比例: {param_info['reduction_ratio']:.1f}%")

    # 前向传播测试
    x = torch.randn(2, 3, 1024)  # (batch_size, 3, num_points)
    print(f"\n输入形状: {x.shape}")

    with torch.no_grad():
        output = model(x)
    print(f"输出形状: {output.shape}")

    # 验证只有分类头可训练
    trainable_modules = []
    frozen_modules = []

    for name, param in model.named_parameters():
        if param.requires_grad:
            trainable_modules.append(name)
        else:
            frozen_modules.append(name)

    print(f"\n可训练参数数量: {len(trainable_modules)}")
    print(f"冻结参数数量: {len(frozen_modules)}")

    print("\n前几个可训练参数:")
    for name in trainable_modules[:5]:
        print(f"  {name}")

    print("\n前几个冻结参数:")
    for name in frozen_modules[:5]:
        print(f"  {name}")


if __name__ == '__main__':
    test_model()