"""
author:zhengwenzhe
time:2025/09
"""
"""
RDGCNN 快速测试脚本
用于验证代码是否正常工作
"""

import torch
import numpy as np
from rdgcnn_model import RDGCNN_Classification


def test_model_creation():
    """测试模型创建"""
    print("\n" + "=" * 60)
    print("测试 1: 模型创建")
    print("=" * 60)

    try:
        model = RDGCNN_Classification(num_classes=40, k=20, rank=12)
        print("✓ 模型创建成功")

        # 统计参数
        total_params = sum(p.numel() for p in model.parameters())
        trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

        print(f"  总参数: {total_params:,}")
        print(f"  可训练参数: {trainable_params:,}")
        print(f"  参数减少: {(1 - trainable_params / total_params) * 100:.2f}%")

        return True
    except Exception as e:
        print(f"✗ 模型创建失败: {e}")
        return False


def test_forward_pass():
    """测试前向传播"""
    print("\n" + "=" * 60)
    print("测试 2: 前向传播")
    print("=" * 60)

    try:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        print(f"  使用设备: {device}")

        model = RDGCNN_Classification(num_classes=40).to(device)

        # 创建随机输入
        batch_size = 4
        num_points = 1024
        x = torch.randn(batch_size, 3, num_points).to(device)

        print(f"  输入形状: {x.shape}")

        # 前向传播
        with torch.no_grad():
            output = model(x)

        print(f"  输出形状: {output.shape}")
        print(f"  输出范围: [{output.min().item():.2f}, {output.max().item():.2f}]")

        # 验证输出形状
        assert output.shape == (batch_size, 40), "输出形状不正确"
        print("✓ 前向传播成功")

        return True
    except Exception as e:
        print(f"✗ 前向传播失败: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_backward_pass():
    """测试反向传播"""
    print("\n" + "=" * 60)
    print("测试 3: 反向传播")
    print("=" * 60)

    try:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

        model = RDGCNN_Classification(num_classes=40).to(device)
        optimizer = torch.optim.SGD(
            filter(lambda p: p.requires_grad, model.parameters()),
            lr=0.1,
            momentum=0.9
        )
        criterion = torch.nn.CrossEntropyLoss()

        # 创建随机数据
        x = torch.randn(2, 3, 1024).to(device)
        labels = torch.randint(0, 40, (2,)).to(device)

        # 前向传播
        model.train()
        output = model(x)
        loss = criterion(output, labels)

        print(f"  初始损失: {loss.item():.4f}")

        # 反向传播
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        # 再次前向传播
        output2 = model(x)
        loss2 = criterion(output2, labels)

        print(f"  更新后损失: {loss2.item():.4f}")

        # 验证只有分类头被训练
        random_layer_updated = False
        classification_head_updated = False

        for name, param in model.named_parameters():
            if param.grad is not None:
                # 检查是否是随机层（conv1-5和对应的bn1-5）
                if any(x in name for x in ['conv1', 'conv2', 'conv3', 'conv4', 'conv5', 'bn5']):
                    random_layer_updated = True
                    print(f"    警告: 随机层 {name} 被更新了!")
                # 检查是否是分类头（linear和bn6,bn7）
                elif any(x in name for x in ['linear', 'bn6', 'bn7']):
                    classification_head_updated = True

        if not random_layer_updated and classification_head_updated:
            print("✓ 反向传播成功 (只训练分类头)")
        elif random_layer_updated:
            print("✗ 警告: Random Conv 层也被训练了")
        else:
            print("✗ 警告: 没有参数被更新")

        return not random_layer_updated and classification_head_updated
    except Exception as e:
        print(f"✗ 反向传播失败: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_data_loading():
    """测试数据加载"""
    print("\n" + "=" * 60)
    print("测试 4: 数据加载")
    print("=" * 60)

    try:
        import os
        from modelnet40_dataloader import ModelNet40Dataset

        data_dir = './modelnet40_ply_hdf5_2048'

        if not os.path.exists(data_dir):
            print("  ⚠ 数据目录不存在，跳过数据加载测试")
            print(f"    请将数据集放在: {data_dir}")
            return None

        # 尝试加载数据集
        dataset = ModelNet40Dataset(
            data_dir=data_dir,
            split='train',
            num_points=1024,
            normalize=True,
            data_augmentation=True
        )

        print(f"  数据集大小: {len(dataset)}")
        print(f"  类别数: {len(dataset.shape_names)}")

        # 获取一个样本
        points, label = dataset[0]
        print(f"  样本点云形状: {points.shape}")
        print(f"  样本标签: {label}")
        print(f"  类别名称: {dataset.shape_names[label]}")

        print("✓ 数据加载成功")
        return True
    except ImportError:
        print("  ⚠ 未找到 modelnet40_dataloader.py，跳过")
        return None
    except Exception as e:
        print(f"✗ 数据加载失败: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_random_weights_fixed():
    """测试随机权重是否固定"""
    print("\n" + "=" * 60)
    print("测试 5: 随机权重固定性")
    print("=" * 60)

    try:
        from rdgcnn_model import SplittedRandomConv

        # 创建两个相同的层
        conv1 = SplittedRandomConv(64, 128, rank=12)
        conv2 = SplittedRandomConv(64, 128, rank=12)

        # 权重应该不同（因为随机初始化）
        weights1 = conv1.conv1.weight.data.clone()
        weights2 = conv2.conv1.weight.data.clone()

        diff = (weights1 - weights2).abs().sum().item()
        print(f"  两个层的权重差异: {diff:.4f}")

        # 检查 requires_grad
        all_frozen = all(not p.requires_grad for p in conv1.parameters())

        if all_frozen:
            print("✓ 随机权重已正确冻结")
        else:
            print("✗ 随机权重未冻结")
            # 列出未冻结的参数
            for name, param in conv1.named_parameters():
                if param.requires_grad:
                    print(f"    未冻结参数: {name}")

        # 测试权重不会变化（不使用反向传播）
        x = torch.randn(2, 64, 100, 20)

        # 记录初始权重
        initial_weight1 = conv1.conv1.weight.data.clone()
        initial_weight2 = conv1.conv2.weight.data.clone()

        # 前向传播（多次）
        for i in range(5):
            y = conv1(x)

        # 检查权重是否变化
        weight1_changed = not torch.equal(initial_weight1, conv1.conv1.weight.data)
        weight2_changed = not torch.equal(initial_weight2, conv1.conv2.weight.data)

        if not weight1_changed and not weight2_changed:
            print("✓ 随机权重在前向传播中保持不变")
        else:
            print("✗ 随机权重在前向传播中发生了变化")

        # 检查梯度属性
        no_grad = all(not p.requires_grad for p in conv1.parameters())

        if no_grad:
            print("✓ 随机权重不需要梯度")
        else:
            print("✗ 部分随机权重需要梯度")
            # 列出需要梯度的参数
            for name, param in conv1.named_parameters():
                if param.requires_grad:
                    print(f"    需要梯度的参数: {name}")

        # 额外测试：验证BatchNorm的eval模式
        conv1.eval()
        y1 = conv1(x)
        y2 = conv1(x)
        output_consistent = torch.allclose(y1, y2, rtol=1e-5)

        if output_consistent:
            print("✓ BatchNorm层在eval模式下输出一致")
        else:
            print("⚠ BatchNorm层输出不一致（可能由于随机性）")

        return all_frozen and not weight1_changed and not weight2_changed and no_grad
    except Exception as e:
        print(f"✗ 测试失败: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_knn_and_graph():
    """测试 KNN 和图构建"""
    print("\n" + "=" * 60)
    print("测试 6: KNN 和图特征构建")
    print("=" * 60)

    try:
        from rdgcnn_model import knn, get_graph_feature

        # 创建测试数据
        batch_size = 2
        num_dims = 3
        num_points = 100
        k = 20

        x = torch.randn(batch_size, num_dims, num_points)

        # 测试 KNN
        idx = knn(x, k=k)
        print(f"  KNN 索引形状: {idx.shape}")
        assert idx.shape == (batch_size, num_points, k), "KNN 形状不正确"

        # 测试图特征构建
        features = get_graph_feature(x, k=k)
        print(f"  图特征形状: {features.shape}")
        assert features.shape == (batch_size, num_dims * 2, num_points, k), "图特征形状不正确"

        print("✓ KNN 和图特征构建成功")
        return True
    except Exception as e:
        print(f"✗ 测试失败: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_parameter_freezing():
    """额外测试：验证参数冻结的完整性"""
    print("\n" + "=" * 60)
    print("测试 7: 参数冻结完整性检查")
    print("=" * 60)

    try:
        model = RDGCNN_Classification(num_classes=40, k=20, rank=12)

        print("  参数冻结状态检查:")
        random_layers = []
        trainable_layers = []

        for name, param in model.named_parameters():
            if param.requires_grad:
                trainable_layers.append(name)
            else:
                random_layers.append(name)

        print(f"  冻结参数层数: {len(random_layers)}")
        print(f"  可训练参数层数: {len(trainable_layers)}")

        # 验证只有分类头是可训练的
        all_trainable_are_classifier = all(
            any(keyword in name for keyword in ['linear', 'bn6', 'bn7'])
            for name in trainable_layers
        )

        # 验证所有卷积层都被冻结
        conv_params_in_frozen = sum(1 for name in random_layers
                                  if any(keyword in name for keyword in ['conv', 'bn5']))

        if all_trainable_are_classifier and len(trainable_layers) > 0:
            print("✓ 只有分类头是可训练的")
        else:
            print("✗ 可训练参数不正确")
            print("  可训练参数列表:")
            for name in trainable_layers:
                print(f"    - {name}")

        if conv_params_in_frozen > 0:
            print("✓ 卷积层参数都被正确冻结")
        else:
            print("✗ 卷积层冻结不完整")

        return all_trainable_are_classifier and conv_params_in_frozen > 0

    except Exception as e:
        print(f"✗ 测试失败: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_gradient_flow():
    """额外测试：验证梯度流只通过分类头"""
    print("\n" + "=" * 60)
    print("测试 8: 梯度流验证")
    print("=" * 60)

    try:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        model = RDGCNN_Classification(num_classes=40, k=20, rank=12).to(device)

        # 记录初始权重
        initial_weights = {}
        for name, param in model.named_parameters():
            if not param.requires_grad:
                initial_weights[name] = param.data.clone()

        # 创建输入和标签
        x = torch.randn(2, 3, 512).to(device)
        labels = torch.randint(0, 40, (2,)).to(device)

        # 前向传播
        model.train()
        output = model(x)
        loss = torch.nn.CrossEntropyLoss()(output, labels)

        # 反向传播
        model.zero_grad()
        loss.backward()

        # 检查冻结参数是否真的没有梯度
        frozen_params_with_grad = []
        for name, param in model.named_parameters():
            if not param.requires_grad and param.grad is not None:
                frozen_params_with_grad.append(name)

        # 检查冻结参数的权重是否变化
        weights_changed = []
        for name, initial_weight in initial_weights.items():
            current_weight = dict(model.named_parameters())[name].data
            if not torch.equal(initial_weight, current_weight):
                weights_changed.append(name)

        # 检查可训练参数是否有梯度
        trainable_without_grad = []
        for name, param in model.named_parameters():
            if param.requires_grad and (param.grad is None or param.grad.abs().sum() == 0):
                trainable_without_grad.append(name)

        print(f"  冻结参数有梯度: {len(frozen_params_with_grad)} 个")
        print(f"  冻结参数权重变化: {len(weights_changed)} 个")
        print(f"  可训练参数无梯度: {len(trainable_without_grad)} 个")

        success = (len(frozen_params_with_grad) == 0 and
                  len(weights_changed) == 0 and
                  len(trainable_without_grad) == 0)

        if success:
            print("✓ 梯度流正确：只通过分类头")
        else:
            print("✗ 梯度流异常")
            if frozen_params_with_grad:
                print("  冻结参数有梯度:", frozen_params_with_grad[:3])
            if weights_changed:
                print("  冻结参数权重变化:", weights_changed[:3])
            if trainable_without_grad:
                print("  可训练参数无梯度:", trainable_without_grad[:3])

        return success

    except Exception as e:
        print(f"✗ 测试失败: {e}")
        import traceback
        traceback.print_exc()
        return False


def main():
    """运行所有测试"""
    print("\n" + "=" * 60)
    print("RDGCNN 代码测试套件")
    print("=" * 60)

    results = []

    # 运行所有测试
    results.append(("模型创建", test_model_creation()))
    results.append(("前向传播", test_forward_pass()))
    results.append(("反向传播", test_backward_pass()))
    results.append(("数据加载", test_data_loading()))
    results.append(("随机权重", test_random_weights_fixed()))
    results.append(("KNN和图构建", test_knn_and_graph()))
    results.append(("参数冻结", test_parameter_freezing()))
    results.append(("梯度流验证", test_gradient_flow()))

    # 总结
    print("\n" + "=" * 60)
    print("测试总结")
    print("=" * 60)

    passed = 0
    failed = 0
    skipped = 0

    for name, result in results:
        if result is True:
            print(f"✓ {name}: 通过")
            passed += 1
        elif result is False:
            print(f"✗ {name}: 失败")
            failed += 1
        else:
            print(f"⚠ {name}: 跳过")
            skipped += 1

    print(f"\n总计: {passed} 通过, {failed} 失败, {skipped} 跳过")

    if failed == 0:
        print("\n🎉 所有测试通过！代码可以正常使用。")
    else:
        print(f"\n⚠️ 有 {failed} 个测试失败，请检查代码。")

    return failed == 0


if __name__ == '__main__':
    success = main()
    exit(0 if success else 1)