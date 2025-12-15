import torch

print("=== 安装检查 ===")
print(f"PyTorch版本: {torch.__version__}")
print(f"CUDA是否可用: {torch.cuda.is_available()}")

if torch.cuda.is_available():
    print(f"PyTorch编译的CUDA版本: {torch.version.cuda}")
    print(f"GPU数量: {torch.cuda.device_count()}")
    print(f"GPU名称: {torch.cuda.get_device_name(0)}")

    # 测试GPU计算
    x = torch.randn(3, 3).cuda()
    print(f"测试张量设备: {x.device}")
    print("✅ GPU计算正常！")
else:
    print("❌ CUDA仍不可用")