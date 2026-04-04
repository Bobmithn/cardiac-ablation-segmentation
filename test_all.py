"""
完整测试脚本
测试所有模块的功能
"""

import torch
import numpy as np
from models.ham_module import HierarchicalHAM
from models.anatomy_prior import AnatomyPriorConstraint
from models.large_kernel_adapter import LargeKernelAdapter
from models.segmentation_network import CardiacAblationSegmentationNetwork, SegmentationLoss
from utils.metrics import SegmentationMetrics
from utils.robustness_test import NoiseSimulator, AnatomyVariationSimulator


def test_ham_module():
    """测试HAM模块"""
    print("=" * 60)
    print("测试HAM模块")
    print("=" * 60)
    
    batch_size = 2
    channels_list = [256, 512, 1024, 2048]
    
    # 创建HAM模块
    ham = HierarchicalHAM(channels_list)
    
    # 创建输入特征
    features = []
    for i, c in enumerate(channels_list):
        h, w = 128 // (2 ** i), 128 // (2 ** i)
        features.append(torch.randn(batch_size, c, h, w))
    
    # 前向传播
    enhanced_features, attention_maps = ham(features)
    
    # 验证输出
    assert len(enhanced_features) == len(features), "输出特征数量不匹配"
    assert len(attention_maps) == len(features), "注意力图数量不匹配"
    
    for i, (orig, enhanced) in enumerate(zip(features, enhanced_features)):
        assert orig.shape == enhanced.shape, f"尺度{i}特征形状不匹配"
    
    print("✓ HAM模块测试通过")
    print(f"  输入特征形状: {[f.shape for f in features]}")
    print(f"  输出特征形状: {[f.shape for f in enhanced_features]}")
    print()


def test_anatomy_prior():
    """测试解剖先验模块"""
    print("=" * 60)
    print("测试解剖先验模块")
    print("=" * 60)
    
    batch_size = 2
    rgb_channels = 256
    
    # 创建解剖先验模块
    anatomy = AnatomyPriorConstraint(rgb_channels, 256, 5)
    
    # 创建输入
    rgb_features = [
        torch.randn(batch_size, rgb_channels, 64, 64),
        torch.randn(batch_size, rgb_channels // 2, 32, 32),
        torch.randn(batch_size, rgb_channels // 4, 16, 16),
    ]
    prior_images = torch.randn(batch_size, 3, 256, 256)
    
    # 前向传播
    constrained_features, loss_dict = anatomy(rgb_features, prior_images)
    
    # 验证输出
    assert len(constrained_features) == len(rgb_features), "输出特征数量不匹配"
    assert 'prior_predictions' in loss_dict, "缺少先验预测"
    assert 'attention_maps' in loss_dict, "缺少注意力图"
    
    print("✓ 解剖先验模块测试通过")
    print(f"  RGB特征形状: {[f.shape for f in rgb_features]}")
    print(f"  约束后形状: {[f.shape for f in constrained_features]}")
    print(f"  先验预测形状: {[p.shape for p in loss_dict['prior_predictions']]}")
    print()


def test_large_kernel_adapter():
    """测试大核适配器"""
    print("=" * 60)
    print("测试大核适配器")
    print("=" * 60)
    
    batch_size = 2
    channels_list = [256, 512, 1024, 2048]
    
    # 测试单一大核
    print("测试单一大核适配器...")
    adapter_single = LargeKernelAdapter(
        channels_list,
        kernel_sizes=[7, 9, 11, 13],
        use_multi_scale=False
    )
    
    features = []
    for i, c in enumerate(channels_list):
        h, w = 128 // (2 ** i), 128 // (2 ** i)
        features.append(torch.randn(batch_size, c, h, w))
    
    adapted_features, attention_maps = adapter_single(features)
    
    assert len(adapted_features) == len(features), "输出特征数量不匹配"
    
    # 测试多尺度大核
    print("测试多尺度大核适配器...")
    adapter_multi = LargeKernelAdapter(
        channels_list,
        use_multi_scale=True
    )
    
    adapted_features_multi, attention_maps_multi = adapter_multi(features)
    
    assert len(adapted_features_multi) == len(features), "输出特征数量不匹配"
    
    print("✓ 大核适配器测试通过")
    print(f"  单一核适配后形状: {[f.shape for f in adapted_features]}")
    print(f"  多尺度适配后形状: {[f.shape for f in adapted_features_multi]}")
    print()


def test_full_network():
    """测试完整网络"""
    print("=" * 60)
    print("测试完整分割网络")
    print("=" * 60)
    
    batch_size = 2
    height, width = 512, 512
    
    # 创建模型
    model = CardiacAblationSegmentationNetwork(
        num_classes=1,
        use_ham=True,
        use_anatomy_prior=True,
        use_large_kernel=True,
        pretrained_encoder=False
    )
    
    # 创建输入
    rgb_images = torch.randn(batch_size, 3, height, width)
    prior_images = torch.randn(batch_size, 3, height, width)
    
    # 前向传播
    outputs = model(rgb_images, prior_images)
    
    # 验证输出
    assert 'segmentation' in outputs, "缺少分割输出"
    assert outputs['segmentation'].shape == (batch_size, 1, height, width), "分割输出形状错误"
    
    print("✓ 完整网络测试通过")
    print(f"  输入RGB图像: {rgb_images.shape}")
    print(f"  输入先验图像: {prior_images.shape}")
    print(f"  输出分割掩码: {outputs['segmentation'].shape}")
    
    if 'ham_attention' in outputs:
        print(f"  HAM注意力图数量: {len(outputs['ham_attention'])}")
    
    if 'large_kernel_attention' in outputs:
        print(f"  大核注意力图数量: {len(outputs['large_kernel_attention'])}")
    
    if 'anatomy_predictions' in outputs:
        print(f"  解剖预测数量: {len(outputs['anatomy_predictions'])}")
    
    # 计算参数量
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    
    print(f"  总参数量: {total_params:,}")
    print(f"  可训练参数量: {trainable_params:,}")
    print()


def test_metrics():
    """测试评估指标"""
    print("=" * 60)
    print("测试评估指标")
    print("=" * 60)
    
    # 创建模拟预测和目标
    pred = torch.randint(0, 2, (4, 1, 128, 128)).float()
    target = torch.randint(0, 2, (4, 1, 128, 128)).float()
    
    metrics = SegmentationMetrics()
    results = metrics.compute_all_metrics(pred, target)
    
    # 验证结果
    assert all(0 <= v <= 1 for k, v in results.items() if 'hd95' not in k), "指标值超出范围"
    
    print("✓ 评估指标测试通过")
    print("  评估结果:")
    for key, value in results.items():
        print(f"    {key}: {value:.4f}")
    print()


def test_loss_function():
    """测试损失函数"""
    print("=" * 60)
    print("测试损失函数")
    print("=" * 60)
    
    batch_size = 2
    height, width = 512, 512
    
    # 创建损失函数
    loss_fn = SegmentationLoss(use_dice=True, use_focal=True)
    
    # 创建输入
    pred = torch.randn(batch_size, 1, height, width)
    target = torch.randint(0, 2, (batch_size, 1, height, width)).float()
    
    # 计算损失
    loss = loss_fn(pred, target)
    
    # 验证损失
    assert isinstance(loss, torch.Tensor), "损失应为Tensor"
    assert loss.item() >= 0, "损失应非负"
    
    print("✓ 损失函数测试通过")
    print(f"  分割损失: {loss.item():.4f}")
    print()


def test_noise_simulator():
    """测试噪声模拟器"""
    print("=" * 60)
    print("测试噪声模拟器")
    print("=" * 60)
    
    images = torch.rand(2, 3, 256, 256)
    
    # 测试各种噪声
    noises = {
        '高斯噪声': lambda: NoiseSimulator.gaussian_noise(images, std=0.1),
        '泊松噪声': lambda: NoiseSimulator.poisson_noise(images, scale=0.1),
        '斑点噪声': lambda: NoiseSimulator.speckle_noise(images, std=0.1),
        '运动模糊': lambda: NoiseSimulator.motion_blur(images, kernel_size=5),
        '条纹伪影': lambda: NoiseSimulator.random_artifact(images, 'stripe'),
        '环形伪影': lambda: NoiseSimulator.random_artifact(images, 'ring'),
    }
    
    for name, noise_fn in noises.items():
        noisy_images = noise_fn()
        assert noisy_images.shape == images.shape, f"{name}形状不匹配"
        assert noisy_images.min() >= 0 and noisy_images.max() <= 1, f"{name}值域错误"
        print(f"  ✓ {name}")
    
    print("✓ 噪声模拟器测试通过")
    print()


def test_anatomy_variation():
    """测试解剖变异模拟器"""
    print("=" * 60)
    print("测试解剖变异模拟器")
    print("=" * 60)
    
    images = torch.rand(2, 3, 256, 256)
    masks = torch.randint(0, 2, (2, 1, 256, 256)).float()
    
    # 测试几何变换
    geo_images, geo_masks = AnatomyVariationSimulator.geometric_transform(
        images, masks
    )
    assert geo_images.shape == images.shape, "几何变换形状不匹配"
    assert geo_masks.shape == masks.shape, "几何变换掩码形状不匹配"
    print("  ✓ 几何变换")
    
    # 测试强度变化
    intensity_images = AnatomyVariationSimulator.intensity_variation(images)
    assert intensity_images.shape == images.shape, "强度变化形状不匹配"
    assert intensity_images.min() >= 0 and intensity_images.max() <= 1, "强度变化值域错误"
    print("  ✓ 强度变化")
    
    print("✓ 解剖变异模拟器测试通过")
    print()


def run_all_tests():
    """运行所有测试"""
    print("\n" + "=" * 60)
    print("RGB心脏消融靶区语义分割框架 - 完整测试")
    print("=" * 60)
    print()
    
    tests = [
        ("HAM模块", test_ham_module),
        ("解剖先验模块", test_anatomy_prior),
        ("大核适配器", test_large_kernel_adapter),
        ("完整网络", test_full_network),
        ("评估指标", test_metrics),
        ("损失函数", test_loss_function),
        ("噪声模拟器", test_noise_simulator),
        ("解剖变异模拟器", test_anatomy_variation),
    ]
    
    passed = 0
    failed = 0
    
    for name, test_fn in tests:
        try:
            test_fn()
            passed += 1
        except Exception as e:
            print(f"✗ {name}测试失败: {str(e)}")
            import traceback
            traceback.print_exc()
            failed += 1
            print()
    
    # 总结
    print("=" * 60)
    print("测试总结")
    print("=" * 60)
    print(f"总测试数: {len(tests)}")
    print(f"通过: {passed}")
    print(f"失败: {failed}")
    print(f"通过率: {passed / len(tests) * 100:.1f}%")
    
    if failed == 0:
        print("\n🎉 所有测试通过！框架已准备就绪。")
    else:
        print(f"\n⚠️  {failed}个测试失败，请检查错误信息。")
    
    print("=" * 60)


if __name__ == "__main__":
    run_all_tests()
