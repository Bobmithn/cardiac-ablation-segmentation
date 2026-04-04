"""
调试模型前向传播
"""

import torch
from models import CardiacAblationSegmentationNetwork

# 创建简化模型
model = CardiacAblationSegmentationNetwork(
    num_classes=1,
    use_ham=False,
    use_anatomy_prior=False,
    use_large_kernel=False,
    pretrained_encoder=False
)

# 创建模拟输入
batch_size = 2
images = torch.randn(batch_size, 3, 256, 256)

# 测试编码器
print("=" * 60)
print("测试编码器")
print("=" * 60)
features = model.encoder(images)
for i, feat in enumerate(features):
    print(f"特征 {i}: {feat.shape}")

print("\n" + "=" * 60)
print("测试完整网络")
print("=" * 60)

# 测试完整网络
try:
    outputs = model(images, None)
    print(f"输出分割: {outputs['segmentation'].shape}")
    print("\n成功！")
except Exception as e:
    print(f"错误: {e}")
    import traceback
    traceback.print_exc()
