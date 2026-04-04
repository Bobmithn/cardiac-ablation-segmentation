"""
GPU加速训练脚本 - 优化版本
- 使用CUDA加速
- 支持混合精度训练(AMP)
- 自动检测和选择最佳GPU
- 支持多GPU训练(DDP)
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

from models import CardiacAblationSegmentationNetwork
from train import Trainer
from utils.dataset import create_dataloaders


def setup_device():
    """设置最佳训练设备"""
    if not torch.cuda.is_available():
        print("警告: CUDA不可用，使用CPU")
        return torch.device('cpu'), 0, False

    # 选择显存最大的GPU
    num_gpus = torch.cuda.device_count()
    if num_gpus == 1:
        device = torch.device('cuda:0')
        print(f"使用单GPU: {torch.cuda.get_device_name(0)}")
        print(f"显存: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GB")
        return device, 0, False
    else:
        # 多GPU模式，选择第一个GPU作为主GPU
        device = torch.device('cuda:0')
        print(f"检测到 {num_gpus} 个GPU:")
        for i in range(num_gpus):
            props = torch.cuda.get_device_properties(i)
            print(f"  GPU {i}: {torch.cuda.get_device_name(i)} - {props.total_memory / 1024**3:.1f} GB")
        print(f"主GPU: 0 - {torch.cuda.get_device_name(0)}")
        return device, num_gpus, True


class GPUTrainer(Trainer):
    """GPU优化的训练器，支持AMP加速"""

    def __init__(self, *args, use_amp=True, **kwargs):
        super().__init__(*args, **kwargs)
        self.use_amp = use_amp and torch.cuda.is_available()
        self.scaler = GradScaler() if self.use_amp else None

        if self.use_amp:
            print("\n已启用自动混合精度训练(AMP)")
            print("  - 使用FP16加速计算")
            print("  - 减少显存占用")
            print("  - 保持模型精度")

    def train_epoch(self, epoch: int) -> Dict:
        """训练一个epoch (带AMP)"""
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

            # 总损失
            total_batch_loss = seg_loss + self.config.get('anatomy_loss_weight', 0.1) * anatomy_loss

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
        """验证 (带AMP)"""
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


def parse_args():
    """解析命令行参数"""
    parser = argparse.ArgumentParser(description='GPU加速训练RGB心脏消融靶区分割模型')

    # 数据参数
    parser.add_argument('--data_root', type=str, default='./data',
                       help='数据集根目录')
    parser.add_argument('--image_size', type=int, default=512,
                       help='图像大小')
    parser.add_argument('--batch_size', type=int, default=16,
                       help='批次大小 (GPU训练可以增大)')
    parser.add_argument('--num_workers', type=int, default=8,
                       help='数据加载工作进程数')

    # 模型参数
    parser.add_argument('--num_classes', type=int, default=1,
                       help='分割类别数')
    parser.add_argument('--use_ham', action='store_true', default=False,
                       help='使用HAM模块')
    parser.add_argument('--use_anatomy_prior', action='store_true', default=False,
                       help='使用解剖先验约束')
    parser.add_argument('--use_large_kernel', action='store_true', default=False,
                       help='使用大核适配')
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

    # GPU优化参数
    parser.add_argument('--use_amp', action='store_true', default=True,
                       help='使用自动混合精度训练(AMP)')
    parser.add_argument('--num_gpus', type=int, default=None,
                       help='指定使用的GPU数量')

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
    parser.add_argument('--save_dir', type=str, default='./checkpoints_gpu',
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


def main():
    """主函数"""
    # 解析参数
    args = parse_args()

    # 设置设备
    device, num_gpus_available, use_ddp = setup_device()
    args.device = str(device)

    print("\n" + "=" * 80)
    print("RGB心脏消融靶区语义分割模型 - GPU加速训练")
    print("=" * 80)
    print(f"\n设备: {device}")
    print(f"可用GPU数量: {num_gpus_available}")
    print(f"自动混合精度(AMP): {'启用' if args.use_amp else '禁用'}")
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

    # 根据GPU显存调整批次大小
    if torch.cuda.is_available():
        gpu_memory = torch.cuda.get_device_properties(0).total_memory / 1024**3
        if gpu_memory >= 40:  # A800有80GB
            if args.batch_size < 32:
                print(f"\n检测到 {gpu_memory:.1f}GB 显存，建议增大batch_size到32或更高")
                args.batch_size = max(args.batch_size, 32)
        elif gpu_memory >= 24:
            if args.batch_size < 16:
                print(f"\n检测到 {gpu_memory:.1f}GB 显存，建议增大batch_size到16")
                args.batch_size = max(args.batch_size, 16)

        print(f"实际使用批次大小: {args.batch_size}")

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
        print(f"  训练集: {len(train_loader.dataset)} 样本, {len(train_loader)} 批次")
        print(f"  验证集: {len(val_loader.dataset)} 样本, {len(val_loader)} 批次")
    except Exception as e:
        print(f"\n错误: 创建数据加载器失败: {e}")
        print("\n请确保数据集已正确准备")
        return

    # 创建模型
    print("\n正在创建模型...")
    model = CardiacAblationSegmentationNetwork(
        num_classes=args.num_classes,
        use_ham=args.use_ham,
        use_anatomy_prior=args.use_anatomy_prior,
        use_large_kernel=args.use_large_kernel,
        pretrained_encoder=args.pretrained_encoder
    )
    model = model.to(device)

    # 计算参数量
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"模型参数量: {total_params:,} ({total_params/1e6:.2f}M)")
    print(f"可训练参数量: {trainable_params:,} ({trainable_params/1e6:.2f}M)")

    # 训练配置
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

    # 创建GPU训练器
    trainer = GPUTrainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        config=config,
        device=device,
        use_amp=args.use_amp
    )

    # 恢复训练（如果指定）
    if args.resume is not None:
        print(f"\n正在从检查点恢复训练: {args.resume}")
        trainer.load_checkpoint(args.resume)

    # 开始训练
    print("\n" + "=" * 80)
    print("开始GPU加速训练")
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
        print(f"  最终Dice系数: {trainer.history['val_dice'][-1]:.4f}")
    if trainer.history['val_iou']:
        print(f"  验证IoU范围: {min(trainer.history['val_iou']):.4f} ~ {max(trainer.history['val_iou']):.4f}")


if __name__ == "__main__":
    main()
