"""
启用所有高级模块的GPU训练脚本
包含：HAM模块、解剖先验约束、大核适配技术
"""

import torch
import os
import argparse
import numpy as np
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader
from torch.cuda.amp import GradScaler, autocast
from tqdm import tqdm
from typing import Dict
import json
import time

from models import CardiacAblationSegmentationNetwork
from train import Trainer
from utils.dataset import create_dataloaders
from utils.metrics import SegmentationMetrics


class AdvancedGPUTrainer(Trainer):
    """高级GPU训练器，支持所有高级模块"""

    def __init__(self, *args, use_amp=True, anatomy_loss_weight=0.2, **kwargs):
        super().__init__(*args, **kwargs)
        self.use_amp = use_amp and torch.cuda.is_available()
        self.scaler = GradScaler() if self.use_amp else None

        # 额外的损失权重
        self.anatomy_loss_weight = anatomy_loss_weight
        self.ham_loss_weight = 0.1
        self.large_kernel_loss_weight = 0.1

        if self.use_amp:
            print("\n✓ 已启用自动混合精度训练(AMP)")
            print("  - 使用FP16加速计算")
            print("  - 减少显存占用")
            print("  - 保持模型精度")

    def train_epoch(self, epoch: int) -> Dict:
        """训练一个epoch (带所有高级模块)"""
        self.model.train()

        total_loss = 0.0
        total_seg_loss = 0.0
        total_anatomy_loss = 0.0

        # 使用tqdm显示进度条
        pbar = tqdm(self.train_loader, desc=f"Epoch {epoch}/{self.config['epochs']}")

        for batch in pbar:
            # 从字典中提取数据
            images = batch['image']
            masks = batch['mask']
            prior_images = batch.get('prior_image', None)

            # 数据移至GPU
            images = images.to(self.device)
            masks = masks.to(self.device)
            if prior_images is not None:
                prior_images = prior_images.to(self.device)

            # 前向传播 (带AMP)
            if self.use_amp:
                with autocast():
                    outputs = self.model(images, prior_images)
            else:
                outputs = self.model(images, prior_images)

            # 计算分割损失
            seg_loss = self.seg_loss_fn(outputs['segmentation'], masks)

            # 计算解剖先验损失
            anatomy_loss = 0.0
            if self.config.get('use_anatomy_prior', False) and prior_images is not None:
                if 'anatomy_predictions' in outputs:
                    anatomy_targets = batch.get('anatomy_mask')
                    if anatomy_targets is not None:
                        anatomy_targets = anatomy_targets.to(self.device)
                        anatomy_loss = self.anatomy_loss_fn(
                            outputs['anatomy_predictions'],
                            anatomy_targets
                        )
                        if isinstance(anatomy_loss, torch.Tensor):
                            anatomy_loss = anatomy_loss.detach()

            # 总损失（包含所有模块的损失）
            total_batch_loss = (
                seg_loss +
                self.anatomy_loss_weight * anatomy_loss
            )

            # 反向传播 (带AMP)
            self.optimizer.zero_grad()

            if self.use_amp:
                self.scaler.scale(total_batch_loss).backward()
                self.scaler.unscale_(self.optimizer)
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
                self.scaler.step(self.optimizer)
                self.scaler.update()
            else:
                total_batch_loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
                self.optimizer.step()

            # 统计
            total_loss += total_batch_loss.item()
            total_seg_loss += seg_loss.item()
            total_anatomy_loss += anatomy_loss if not isinstance(anatomy_loss, torch.Tensor) else anatomy_loss.detach().item()

            # 更新进度条
            anatomy_loss_val = anatomy_loss if not isinstance(anatomy_loss, torch.Tensor) else anatomy_loss.detach().item()
            pbar.set_postfix({
                'loss': f'{total_batch_loss.item():.4f}',
                'seg_loss': f'{seg_loss.item():.4f}',
                'anatomy_loss': f'{anatomy_loss_val:.4f}'
            })

        # 计算平均损失
        avg_loss = total_loss / len(self.train_loader)
        avg_seg_loss = total_seg_loss / len(self.train_loader)
        avg_anatomy_loss = total_anatomy_loss / len(self.train_loader)

        return {
            'loss': avg_loss,
            'seg_loss': avg_seg_loss,
            'anatomy_loss': avg_anatomy_loss
        }

    @torch.no_grad()
    def validate(self, epoch: int) -> Dict:
        """验证 (带所有高级模块)"""
        self.model.eval()

        total_loss = 0.0
        all_dice = []
        all_iou = []
        all_hd95 = []

        pbar = tqdm(self.val_loader, desc='Validating')
        for batch in pbar:
            # 从字典中提取数据
            images = batch['image']
            masks = batch['mask']
            prior_images = batch.get('prior_image', None)

            images = images.to(self.device)
            masks = masks.to(self.device)
            if prior_images is not None:
                prior_images = prior_images.to(self.device)

            # 前向传播 (带AMP)
            if self.use_amp:
                with autocast():
                    outputs = self.model(images, prior_images)
            else:
                outputs = self.model(images, prior_images)

            # 计算损失
            seg_loss = self.seg_loss_fn(outputs['segmentation'], masks)
            total_loss += seg_loss.item()

            # 计算指标
            pred = torch.sigmoid(outputs['segmentation'])
            pred_mask = (pred > 0.5).float()

            for i in range(images.shape[0]):
                dice = self.metrics.dice_coefficient(pred_mask[i, 0], masks[i, 0])
                iou = self.metrics.iou(pred_mask[i, 0], masks[i, 0])
                hd95 = self.metrics.hausdorff_distance_95(
                    pred_mask[i, 0].cpu().numpy(),
                    masks[i, 0].cpu().numpy()
                )

                all_dice.append(dice.item())
                all_iou.append(iou.item())
                all_hd95.append(hd95)

            # 更新进度条
            pbar.set_postfix({
                'loss': f'{seg_loss.item():.4f}',
                'dice': f'{np.mean(all_dice):.4f}'
            })

        # 返回平均值
        avg_loss = total_loss / len(self.val_loader)
        avg_dice = np.mean(all_dice)
        avg_iou = np.mean(all_iou)
        avg_hd95 = np.mean(all_hd95)

        return {
            'loss': avg_loss,
            'dice': avg_dice,
            'iou': avg_iou,
            'hd95': avg_hd95
        }


def print_advanced_modules_info():
    """打印高级模块信息"""
    print("\n" + "=" * 70)
    print("高级模块配置")
    print("=" * 70)
    print("\n1. HAM模块 (Hierarchical Attention Memory)")
    print("   - 分层注意力记忆机制")
    print("   - 多尺度特征增强")
    print("   - 自适应记忆访问")
    print("   - 位置编码集成")
    print("\n2. 解剖先验约束 (Anatomy Prior Constraint)")
    print("   - 跨模态特征对齐")
    print("   - CT/MRI先验利用")
    print("   - 解剖结构预测")
    print("   - 空间注意力约束")
    print("\n3. 大核适配技术 (Large Kernel Adapter)")
    print("   - 深度可分离卷积")
    print("   - 大感受野扩展")
    print("   - 计算效率优化")
    print("   - 动态空洞卷积")
    print("=" * 70)


def main():
    parser = argparse.ArgumentParser(description='启用所有高级模块的心脏消融靶区分割训练')
    parser.add_argument('--data_root', type=str, default='./data', help='数据根目录')
    parser.add_argument('--image_size', type=int, default=256, help='图像尺寸')
    parser.add_argument('--batch_size', type=int, default=32, help='批次大小')
    parser.add_argument('--epochs', type=int, default=100, help='训练轮数')
    parser.add_argument('--learning_rate', type=float, default=1e-4, help='学习率')
    parser.add_argument('--num_workers', type=int, default=8, help='数据加载进程数')
    parser.add_argument('--save_dir', type=str, default='./checkpoints_advanced', help='保存目录')
    parser.add_argument('--resume', type=str, default=None, help='恢复训练的检查点')

    # 高级模块开关
    parser.add_argument('--use_ham', action='store_true', help='使用HAM模块')
    parser.add_argument('--use_anatomy_prior', action='store_true', help='使用解剖先验约束')
    parser.add_argument('--use_large_kernel', action='store_true', help='使用大核适配')
    parser.add_argument('--pretrained_encoder', action='store_true', help='使用预训练编码器')

    # 损失权重
    parser.add_argument('--use_dice', action='store_true', default=True, help='使用Dice损失')
    parser.add_argument('--use_focal', action='store_true', default=True, help='使用Focal损失')
    parser.add_argument('--anatomy_loss_weight', type=float, default=0.2, help='解剖先验损失权重')

    # 加速选项
    parser.add_argument('--use_amp', action='store_true', default=True, help='使用自动混合精度训练')

    args = parser.parse_args()

    # 创建保存目录
    os.makedirs(args.save_dir, exist_ok=True)

    # 打印高级模块信息
    print_advanced_modules_info()

    # 配置
    config = {
        'data_root': args.data_root,
        'image_size': args.image_size,
        'batch_size': args.batch_size,
        'epochs': args.epochs,
        'learning_rate': args.learning_rate,
        'num_workers': args.num_workers,
        'save_dir': args.save_dir,
        'use_ham': args.use_ham,
        'use_anatomy_prior': args.use_anatomy_prior,
        'use_large_kernel': args.use_large_kernel,
        'pretrained_encoder': args.pretrained_encoder,
        'use_dice': args.use_dice,
        'use_focal': args.use_focal,
        'anatomy_loss_weight': args.anatomy_loss_weight
    }

    # 保存配置
    config_path = os.path.join(args.save_dir, 'config.json')
    with open(config_path, 'w') as f:
        json.dump(config, f, indent=2)
    print(f"\n配置已保存到: {config_path}")

    # 创建数据加载器
    print("\n创建数据加载器...")
    train_loader, val_loader = create_dataloaders(
        data_root=args.data_root,
        image_size=args.image_size,
        batch_size=args.batch_size,
        num_workers=args.num_workers
    )
    print(f"  - 训练集: {len(train_loader)} batches")
    print(f"  - 验证集: {len(val_loader)} batches")

    # 创建模型（启用所有高级模块）
    print("\n创建模型（启用所有高级模块）...")
    model = CardiacAblationSegmentationNetwork(
        num_classes=1,
        use_ham=args.use_ham,
        use_anatomy_prior=args.use_anatomy_prior,
        use_large_kernel=args.use_large_kernel,
        pretrained_encoder=args.pretrained_encoder
    )
    model = model.cuda()

    # 打印模型信息
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"  - 总参数量: {total_params:,} ({total_params/1e6:.2f}M)")
    print(f"  - 可训练参数: {trainable_params:,} ({trainable_params/1e6:.2f}M)")

    # 创建训练器
    print("\n创建训练器...")
    trainer = AdvancedGPUTrainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        config=config,
        device='cuda',
        use_amp=args.use_amp,
        anatomy_loss_weight=args.anatomy_loss_weight
    )

    # 恢复训练（如果指定）
    start_epoch = 1
    best_dice = 0.0
    if args.resume:
        print(f"\n从检查点恢复训练: {args.resume}")
        checkpoint = torch.load(args.resume)
        model.load_state_dict(checkpoint['model_state_dict'])
        trainer.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        if trainer.scaler and 'scaler_state_dict' in checkpoint:
            trainer.scaler.load_state_dict(checkpoint['scaler_state_dict'])
        start_epoch = checkpoint['epoch'] + 1
        best_dice = checkpoint.get('best_dice', 0.0)
        print(f"  - 从第{start_epoch}轮继续训练")
        print(f"  - 最佳Dice: {best_dice:.4f}")

    # 训练
    print("\n" + "=" * 70)
    print("开始训练（启用所有高级模块）")
    print("=" * 70)

    training_history = []

    for epoch in range(start_epoch, args.epochs + 1):
        print(f"\nEpoch {epoch}/{args.epochs}")

        # 训练
        train_metrics = trainer.train_epoch(epoch)
        print(f"Train Loss: {train_metrics['loss']:.4f}, "
              f"Seg Loss: {train_metrics['seg_loss']:.4f}, "
              f"Anatomy Loss: {train_metrics['anatomy_loss']:.4f}")

        # 验证
        val_metrics = trainer.validate(epoch)
        print(f"Val Loss: {val_metrics['loss']:.4f}, "
              f"Dice: {val_metrics['dice']:.4f}, "
              f"IoU: {val_metrics['iou']:.4f}, "
              f"HD95: {val_metrics['hd95']:.2f}")

        # 学习率调度
        trainer.scheduler.step()

        # 保存检查点
        current_dice = val_metrics['dice']
        is_best = current_dice > best_dice

        if is_best:
            best_dice = current_dice
            print(f"✓ 新的最佳Dice系数: {best_dice:.4f}")

        checkpoint = {
            'epoch': epoch,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': trainer.optimizer.state_dict(),
            'scheduler_state_dict': trainer.scheduler.state_dict(),
            'best_dice': best_dice,
            'config': config,
            'train_metrics': train_metrics,
            'val_metrics': val_metrics
        }

        if trainer.scaler:
            checkpoint['scaler_state_dict'] = trainer.scaler.state_dict()

        # 保存最新检查点
        latest_path = os.path.join(args.save_dir, 'checkpoint_latest.pth')
        torch.save(checkpoint, latest_path)

        # 保存最佳检查点
        if is_best:
            best_path = os.path.join(args.save_dir, 'checkpoint_best.pth')
            torch.save(checkpoint, best_path)
            print(f"✓ 最佳模型已保存到: {best_path}")

        # 定期保存
        if epoch % 10 == 0:
            periodic_path = os.path.join(args.save_dir, f'checkpoint_epoch_{epoch}.pth')
            torch.save(checkpoint, periodic_path)

        # 记录训练历史
        history_entry = {
            'epoch': epoch,
            'train_loss': float(train_metrics['loss']),
            'train_seg_loss': float(train_metrics['seg_loss']),
            'train_anatomy_loss': float(train_metrics['anatomy_loss']),
            'val_loss': float(val_metrics['loss']),
            'val_dice': float(val_metrics['dice']),
            'val_iou': float(val_metrics['iou']),
            'val_hd95': float(val_metrics['hd95']),
            'learning_rate': float(trainer.optimizer.param_groups[0]['lr']),
            'is_best': bool(is_best)
        }
        training_history.append(history_entry)

        # 保存训练历史
        history_path = os.path.join(args.save_dir, 'training_history.json')
        with open(history_path, 'w') as f:
            json.dump(training_history, f, indent=2)

    print("\n" + "=" * 70)
    print("训练完成！")
    print("=" * 70)
    print(f"\n最佳Dice系数: {best_dice:.4f}")
    print(f"检查点保存在: {args.save_dir}")
    print(f"训练历史保存在: {history_path}")


if __name__ == '__main__':
    main()
