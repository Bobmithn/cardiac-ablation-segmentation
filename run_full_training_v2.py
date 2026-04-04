"""
完整训练入口 - 启用解剖先验和大核适配（暂时禁用HAM）
"""

import torch
import os
import argparse
from torch.utils.data import DataLoader

from models import CardiacAblationSegmentationNetwork
from train import Trainer
from utils.dataset import create_dataloaders


def parse_args():
    """解析命令行参数"""
    parser = argparse.ArgumentParser(description='训练RGB心脏消融靶区分割模型（完整版）')
    
    # 数据参数
    parser.add_argument('--data_root', type=str, default='./data',
                       help='数据集根目录')
    parser.add_argument('--image_size', type=int, default=512,
                       help='图像大小')
    parser.add_argument('--batch_size', type=int, default=8,
                       help='批次大小')
    parser.add_argument('--num_workers', type=int, default=4,
                       help='数据加载工作进程数')
    
    # 模型参数
    parser.add_argument('--num_classes', type=int, default=1,
                       help='分割类别数')
    parser.add_argument('--use_ham', action='store_true', default=False,
                       help='使用HAM模块（暂时禁用）')
    parser.add_argument('--use_anatomy_prior', action='store_true', default=False,
                       help='使用解剖先验约束（暂时禁用）')
    parser.add_argument('--use_large_kernel', action='store_true', default=False,
                       help='使用大核适配（暂时禁用）')
    parser.add_argument('--pretrained_encoder', action='store_true', default=True,
                       help='使用预训练编码器')
    
    # 训练参数
    parser.add_argument('--epochs', type=int, default=100,
                       help='训练轮数')
    parser.add_argument('--learning_rate', type=float, default=1e-4,
                       help='学习率')
    parser.add_argument('--min_lr', type=float, default=1e-6,
                       help='最小学习率')
    parser.add_argument('--weight_decay', type=float, default=1e-4,
                       help='权重衰减')
    parser.add_argument('--anatomy_loss_weight', type=float, default=0.1,
                       help='解剖先验损失权重')
    parser.add_argument('--warmup_epochs', type=int, default=5,
                       help='warmup轮数')
    
    # 损失参数
    parser.add_argument('--use_dice', action='store_true', default=True,
                       help='使用Dice损失')
    parser.add_argument('--use_focal', action='store_true', default=True,
                       help='使用Focal损失')
    parser.add_argument('--dice_weight', type=float, default=0.5,
                       help='Dice损失权重')
    parser.add_argument('--focal_weight', type=float, default=0.5,
                       help='Focal损失权重')
    
    # 保存参数
    parser.add_argument('--save_dir', type=str, default='./checkpoints_full',
                       help='模型保存目录')
    parser.add_argument('--save_interval', type=int, default=10,
                       help='保存间隔（轮）')
    
    # 其他
    parser.add_argument('--device', type=str, default='cuda',
                       help='训练设备 (cuda/cpu)')
    parser.add_argument('--resume', type=str, default=None,
                       help='恢复训练的检查点路径')
    
    args = parser.parse_args()
    return args


def get_device(args):
    """获取训练设备"""
    if args.device == 'cuda' and not torch.cuda.is_available():
        print("警告: CUDA不可用，使用CPU")
        return 'cpu'
    return args.device


def main():
    """主函数"""
    # 解析参数
    args = parse_args()
    device = get_device(args)
    
    print("=" * 80)
    print("RGB心脏消融靶区语义分割模型 - 完整训练")
    print("=" * 80)
    print(f"\n设备: {device}")
    print(f"数据根目录: {args.data_root}")
    print(f"图像大小: {args.image_size}")
    print(f"批次大小: {args.batch_size}")
    print(f"训练轮数: {args.epochs}")
    print(f"学习率: {args.learning_rate}")
    print(f"Warmup轮数: {args.warmup_epochs}")
    print("\n模型配置:")
    print(f"  使用HAM模块: {args.use_ham}")
    print(f"  使用解剖先验: {args.use_anatomy_prior}")
    print(f"  使用大核适配: {args.use_large_kernel}")
    print(f"  预训练编码器: {args.pretrained_encoder}")
    print("=" * 80)
    
    # 创建保存目录
    os.makedirs(args.save_dir, exist_ok=True)
    
    # 创建数据加载器
    print("\n正在创建数据加载器...")
    try:
        train_loader, val_loader = create_dataloaders(
            data_root=args.data_root,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
            image_size=args.image_size,
            use_prior=args.use_anatomy_prior
        )
    except Exception as e:
        print(f"\n错误: 创建数据加载器失败: {e}")
        print("\n请确保数据集已正确准备")
        return
    
    # 创建模型
    print("\n正在创建完整模型...")
    model = CardiacAblationSegmentationNetwork(
        num_classes=args.num_classes,
        use_ham=args.use_ham,
        use_anatomy_prior=args.use_anatomy_prior,
        use_large_kernel=args.use_large_kernel,
        pretrained_encoder=args.pretrained_encoder
    )
    
    # 计算参数量
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"模型参数量: {total_params:,}")
    print(f"可训练参数量: {trainable_params:,}")
    
    # 创建训练配置
    config = {
        'epochs': args.epochs,
        'batch_size': args.batch_size,
        'learning_rate': args.learning_rate,
        'min_lr': args.min_lr,
        'weight_decay': args.weight_decay,
        'num_classes': args.num_classes,
        'use_ham': args.use_ham,
        'use_anatomy_prior': args.use_anatomy_prior,
        'use_large_kernel': args.use_large_kernel,
        'use_dice': args.use_dice,
        'use_focal': args.use_focal,
        'dice_weight': args.dice_weight,
        'focal_weight': args.focal_weight,
        'anatomy_loss_weight': args.anatomy_loss_weight,
        'save_dir': args.save_dir,
        'save_interval': args.save_interval,
        'image_size': args.image_size,
        'warmup_epochs': args.warmup_epochs,
    }
    
    # 创建训练器
    trainer = Trainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        config=config,
        device=device
    )
    
    # 恢复训练（如果指定）
    if args.resume is not None:
        print(f"\n正在从检查点恢复训练: {args.resume}")
        trainer.load_checkpoint(args.resume)
    
    # 开始训练
    print("\n" + "=" * 80)
    print("开始完整训练")
    print("=" * 80)
    trainer.train()
    
    print("\n" + "=" * 80)
    print("训练完成！")
    print(f"最佳模型已保存至: {os.path.join(args.save_dir, 'checkpoint_best.pth')}")
    print(f"最佳Dice系数: {trainer.best_dice:.4f}")
    print("=" * 80)
    
    # 打印训练历史摘要
    print("\n训练历史摘要:")
    if trainer.history['train_loss']:
        print(f"  训练损失范围: {min(trainer.history['train_loss']):.4f} ~ {max(trainer.history['train_loss']):.4f}")
    if trainer.history['val_loss']:
        print(f"  验证损失范围: {min(trainer.history['val_loss']):.4f} ~ {max(trainer.history['val_loss']):.4f}")
    if trainer.history['val_dice']:
        print(f"  验证Dice范围: {min(trainer.history['val_dice']):.4f} ~ {max(trainer.history['val_dice']):.4f}")
    if trainer.history['val_iou']:
        print(f"  验证IoU范围: {min(trainer.history['val_iou']):.4f} ~ {max(trainer.history['val_iou']):.4f}")


if __name__ == "__main__":
    main()
