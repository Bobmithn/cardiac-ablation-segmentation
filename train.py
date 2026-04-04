"""
训练脚本
"""

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
import numpy as np
from typing import Dict, Optional
import os
import json
from tqdm import tqdm

from models.segmentation_network import CardiacAblationSegmentationNetwork, SegmentationLoss
from models.anatomy_prior import AnatomyConsistencyLoss
from utils.metrics import SegmentationMetrics


class Trainer:
    """训练器"""
    
    def __init__(self,
                 model: nn.Module,
                 train_loader: DataLoader,
                 val_loader: DataLoader,
                 config: Dict,
                 device: str = 'cuda'):
        """
        Args:
            model: 分割模型
            train_loader: 训练数据加载器
            val_loader: 验证数据加载器
            config: 配置字典
            device: 设备
        """
        self.model = model.to(device)
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.config = config
        self.device = device
        
        # 损失函数
        self.seg_loss_fn = SegmentationLoss(
            use_dice=config.get('use_dice', True),
            use_focal=config.get('use_focal', True),
            dice_weight=config.get('dice_weight', 0.5),
            focal_weight=config.get('focal_weight', 0.5)
        )
        
        if config.get('use_anatomy_prior', False):
            self.anatomy_loss_fn = AnatomyConsistencyLoss()
        
        # 优化器
        self.optimizer = AdamW(
            self.model.parameters(),
            lr=config.get('learning_rate', 1e-4),
            weight_decay=config.get('weight_decay', 1e-4),
            betas=(0.9, 0.999)
        )
        
        # 学习率调度器
        self.scheduler = CosineAnnealingLR(
            self.optimizer,
            T_max=config.get('epochs', 100),
            eta_min=config.get('min_lr', 1e-6)
        )
        
        # 指标
        self.metrics = SegmentationMetrics()
        
        # 训练历史
        self.history = {
            'train_loss': [],
            'val_loss': [],
            'val_dice': [],
            'val_iou': [],
            'val_hd95': []
        }
        
        # 最佳模型
        self.best_dice = 0.0
        
    def train_epoch(self, epoch: int) -> Dict:
        """训练一个epoch"""
        self.model.train()
        
        total_loss = 0.0
        total_seg_loss = 0.0
        total_anatomy_loss = 0.0
        
        pbar = tqdm(self.train_loader, desc=f"Epoch {epoch}")
        
        for batch in pbar:
            # 获取数据
            images = batch['image'].to(self.device)
            masks = batch['mask'].to(self.device)
            prior_images = batch.get('prior_image')
            
            if prior_images is not None:
                prior_images = prior_images.to(self.device)
            
            # 前向传播
            self.optimizer.zero_grad()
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
        
        # 反向传播
        total_batch_loss.backward()
        
        # 梯度裁剪
        torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
        
        # 优化器步进
        self.optimizer.step()
        
        # 统计
        total_loss += total_batch_loss.item()
        total_seg_loss += seg_loss.item()
        total_anatomy_loss += anatomy_loss if not isinstance(anatomy_loss, torch.Tensor) else anatomy_loss.detach().item()
        
        # 更新进度条
        anatomy_loss_val = anatomy_loss if not isinstance(anatomy_loss, torch.Tensor) else anatomy_loss.detach().item()
        pbar.set_postfix({
            'loss': total_batch_loss.item(),
            'seg_loss': seg_loss.item(),
            'anatomy_loss': anatomy_loss_val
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
        """验证"""
        self.model.eval()
        
        total_loss = 0.0
        all_dice = []
        all_iou = []
        all_hd95 = []
        
        for batch in tqdm(self.val_loader, desc="Validating"):
            # 获取数据
            images = batch['image'].to(self.device)
            masks = batch['mask'].to(self.device)
            prior_images = batch.get('prior_image')
            
            if prior_images is not None:
                prior_images = prior_images.to(self.device)
            
            # 前向传播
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
        
        # 计算平均指标
        avg_loss = total_loss / len(self.val_loader)
        avg_dice = np.mean(all_dice)
        avg_iou = np.mean(all_iou)
        avg_hd95 = np.mean(all_hd95)
        
        # 更新历史
        self.history['val_loss'].append(avg_loss)
        self.history['val_dice'].append(avg_dice)
        self.history['val_iou'].append(avg_iou)
        self.history['val_hd95'].append(avg_hd95)
        
        # 保存最佳模型
        if avg_dice > self.best_dice:
            self.best_dice = avg_dice
            self.save_checkpoint(epoch, is_best=True)
        
        return {
            'loss': avg_loss,
            'dice': avg_dice,
            'iou': avg_iou,
            'hd95': avg_hd95
        }
    
    def train(self):
        """完整训练流程"""
        epochs = self.config.get('epochs', 100)
        save_dir = self.config.get('save_dir', './checkpoints')
        
        # 创建保存目录
        os.makedirs(save_dir, exist_ok=True)
        
        print("=" * 60)
        print("开始训练")
        print("=" * 60)
        print(f"Epochs: {epochs}")
        print(f"Batch Size: {self.config.get('batch_size', 8)}")
        print(f"Learning Rate: {self.config.get('learning_rate', 1e-4)}")
        print(f"Device: {self.device}")
        print("=" * 60)
        
        for epoch in range(1, epochs + 1):
            # 训练
            train_results = self.train_epoch(epoch)
            self.history['train_loss'].append(train_results['loss'])
            
            # 验证
            val_results = self.validate(epoch)
            
            # 学习率调度
            self.scheduler.step()
            
            # 打印结果
            print(f"\nEpoch {epoch}/{epochs}")
            print(f"  Train Loss: {train_results['loss']:.4f}")
            print(f"  Val Loss: {val_results['loss']:.4f}")
            print(f"  Val Dice: {val_results['dice']:.4f} (Best: {self.best_dice:.4f})")
            print(f"  Val IoU: {val_results['iou']:.4f}")
            print(f"  Val HD95: {val_results['hd95']:.2f}")
            print(f"  Learning Rate: {self.optimizer.param_groups[0]['lr']:.6f}")
            
            # 保存检查点
            if epoch % self.config.get('save_interval', 10) == 0:
                self.save_checkpoint(epoch)
            
            # 保存历史
            self.save_history(save_dir)
        
        print("\n训练完成！")
        print(f"最佳Dice系数: {self.best_dice:.4f}")
    
    def save_checkpoint(self, epoch: int, is_best: bool = False):
        """保存检查点"""
        save_dir = self.config.get('save_dir', './checkpoints')
        
        checkpoint = {
            'epoch': epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': self.scheduler.state_dict(),
            'history': self.history,
            'best_dice': self.best_dice,
            'config': self.config
        }
        
        # 保存最新检查点
        checkpoint_path = os.path.join(save_dir, 'checkpoint_latest.pth')
        torch.save(checkpoint, checkpoint_path)
        
        # 保存最佳检查点
        if is_best:
            best_path = os.path.join(save_dir, 'checkpoint_best.pth')
            torch.save(checkpoint, best_path)
    
    def save_history(self, save_dir: str):
        """保存训练历史"""
        history_path = os.path.join(save_dir, 'training_history.json')
        with open(history_path, 'w') as f:
            json.dump(self.history, f, indent=2)
    
    def load_checkpoint(self, checkpoint_path: str):
        """加载检查点"""
        checkpoint = torch.load(checkpoint_path, map_location=self.device)
        
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        self.history = checkpoint['history']
        self.best_dice = checkpoint['best_dice']
        
        print(f"已加载检查点: {checkpoint_path}")
        print(f"Epoch: {checkpoint['epoch']}")
        print(f"Best Dice: {self.best_dice:.4f}")


if __name__ == "__main__":
    # 示例配置
    config = {
        'epochs': 100,
        'batch_size': 8,
        'learning_rate': 1e-4,
        'min_lr': 1e-6,
        'weight_decay': 1e-4,
        'use_dice': True,
        'use_focal': True,
        'dice_weight': 0.5,
        'focal_weight': 0.5,
        'use_ham': True,
        'use_anatomy_prior': True,
        'use_large_kernel': True,
        'anatomy_loss_weight': 0.1,
        'save_dir': './checkpoints',
        'save_interval': 10,
    }
    
    print("训练脚本已准备就绪")
    print("请在数据集准备完成后运行训练")
