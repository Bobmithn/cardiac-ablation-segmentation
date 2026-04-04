"""
简化版训练入口 - 先测试基础功能
"""

import torch
import os
import argparse
from torch.utils.data import DataLoader

from models import CardiacAblationSegmentationNetwork
from train import Trainer
from utils.dataset import create_dataloaders


def main():
    """主函数"""
    print("=" * 80)
    print("RGB心脏消融靶区语义分割模型 - 简化训练测试")
    print("=" * 80)
    
    # 创建保存目录
    save_dir = './checkpoints_simple'
    os.makedirs(save_dir, exist_ok=True)
    
    # 创建数据加载器
    print("\n正在创建数据加载器...")
    try:
        train_loader, val_loader = create_dataloaders(
            data_root='./data',
            batch_size=4,
            num_workers=0,  # CPU训练时设置为0
            image_size=256,
            use_prior=False  # 先禁用先验简化测试
        )
    except Exception as e:
        print(f"\n错误: 创建数据加载器失败: {e}")
        return
    
    # 创建简化的模型（禁用复杂模块）
    print("\n正在创建简化模型...")
    model = CardiacAblationSegmentationNetwork(
        num_classes=1,
        use_ham=False,      # 暂时禁用HAM
        use_anatomy_prior=False,  # 暂时禁用解剖先验
        use_large_kernel=False,   # 暂时禁用大核
        pretrained_encoder=False  # 不使用预训练加快速度
    )
    
    # 计算参数量
    total_params = sum(p.numel() for p in model.parameters())
    print(f"模型参数量: {total_params:,}")
    
    # 创建简化的训练配置
    config = {
        'epochs': 3,
        'batch_size': 4,
        'learning_rate': 1e-4,
        'min_lr': 1e-6,
        'weight_decay': 1e-4,
        'num_classes': 1,
        'use_ham': False,
        'use_anatomy_prior': False,
        'use_large_kernel': False,
        'use_dice': True,
        'use_focal': True,
        'dice_weight': 0.5,
        'focal_weight': 0.5,
        'anatomy_loss_weight': 0.0,
        'save_dir': save_dir,
        'save_interval': 1,
        'image_size': 256,
    }
    
    # 创建训练器
    trainer = Trainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        config=config,
        device='cpu'
    )
    
    # 开始训练
    print("\n" + "=" * 80)
    print("开始简化训练（3个epoch）")
    print("=" * 80)
    trainer.train()
    
    print("\n" + "=" * 80)
    print("简化训练完成！")
    print(f"最佳Dice系数: {trainer.best_dice:.4f}")
    print("=" * 80)


if __name__ == "__main__":
    main()
