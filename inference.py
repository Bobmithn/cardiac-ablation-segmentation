"""
推理脚本
"""

import torch
import torch.nn as nn
from typing import Dict, Optional, List
import numpy as np
from PIL import Image
import matplotlib.pyplot as plt
from torchvision import transforms

from models.segmentation_network import CardiacAblationSegmentationNetwork


class CardiacAblationInference:
    """心脏消融靶区分割推理类"""
    
    def __init__(self, 
                 checkpoint_path: str,
                 config: Optional[Dict] = None,
                 device: str = 'cuda'):
        """
        Args:
            checkpoint_path: 模型检查点路径
            config: 模型配置（可选）
            device: 推理设备
        """
        self.device = device
        
        # 加载检查点
        checkpoint = torch.load(checkpoint_path, map_location=device)
        
        # 获取配置
        if config is None:
            config = checkpoint.get('config', {})
        
        # 创建模型
        self.model = CardiacAblationSegmentationNetwork(
            num_classes=config.get('num_classes', 1),
            use_ham=config.get('use_ham', True),
            use_anatomy_prior=config.get('use_anatomy_prior', True),
            use_large_kernel=config.get('use_large_kernel', True),
            pretrained_encoder=False
        )
        
        # 加载模型权重
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.model.to(device)
        self.model.eval()
        
        print(f"已加载模型: {checkpoint_path}")
        print(f"最佳Dice系数: {checkpoint.get('best_dice', 0):.4f}")
    
    @torch.no_grad()
    def predict(self, 
                rgb_image: np.ndarray,
                prior_image: Optional[np.ndarray] = None,
                threshold: float = 0.5) -> np.ndarray:
        """
        预测单张图像
        
        Args:
            rgb_image: (H, W, 3) RGB图像（numpy数组，值域0-255）
            prior_image: (H, W, 3) CT/MRI先验图像（可选）
            threshold: 分割阈值
        Returns:
            mask: (H, W) 二值分割掩码（0或1）
        """
        # 图像预处理
        transform = transforms.Compose([
            transforms.ToPILImage(),
            transforms.Resize((512, 512)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                                std=[0.229, 0.224, 0.225])
        ])
        
        # 转换RGB图像
        rgb_tensor = transform(rgb_image.astype(np.uint8)).unsqueeze(0).to(self.device)
        
        # 转换先验图像（如果有）
        prior_tensor = None
        if prior_image is not None:
            prior_tensor = transform(prior_image.astype(np.uint8)).unsqueeze(0).to(self.device)
        
        # 推理
        outputs = self.model(rgb_tensor, prior_tensor)
        pred = torch.sigmoid(outputs['segmentation'])
        
        # 调整回原始尺寸
        pred = torch.nn.functional.interpolate(
            pred,
            size=(rgb_image.shape[0], rgb_image.shape[1]),
            mode='bilinear',
            align_corners=False
        )
        
        # 二值化
        mask = (pred.squeeze().cpu().numpy() > threshold).astype(np.uint8)
        
        return mask
    
    @torch.no_grad()
    def predict_batch(self, 
                      rgb_images: List[np.ndarray],
                      prior_images: Optional[List[np.ndarray]] = None,
                      threshold: float = 0.5) -> List[np.ndarray]:
        """
        批量预测
        
        Args:
            rgb_images: RGB图像列表
            prior_images: 先验图像列表（可选）
            threshold: 分割阈值
        Returns:
            masks: 分割掩码列表
        """
        transform = transforms.Compose([
            transforms.ToPILImage(),
            transforms.Resize((512, 512)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                                std=[0.229, 0.224, 0.225])
        ])
        
        # 预处理RGB图像
        rgb_tensors = []
        original_sizes = []
        for img in rgb_images:
            rgb_tensors.append(transform(img.astype(np.uint8)))
            original_sizes.append((img.shape[0], img.shape[1]))
        
        rgb_batch = torch.stack(rgb_tensors).to(self.device)
        
        # 预处理先验图像
        prior_batch = None
        if prior_images is not None:
            prior_tensors = []
            for img in prior_images:
                prior_tensors.append(transform(img.astype(np.uint8)))
            prior_batch = torch.stack(prior_tensors).to(self.device)
        
        # 推理
        outputs = self.model(rgb_batch, prior_batch)
        pred = torch.sigmoid(outputs['segmentation'])
        
        # 处理每张图像
        masks = []
        for i in range(len(rgb_images)):
            h, w = original_sizes[i]
            pred_i = pred[i:i+1]
            
            # 调整尺寸
            pred_resized = torch.nn.functional.interpolate(
                pred_i,
                size=(h, w),
                mode='bilinear',
                align_corners=False
            )
            
            # 二值化
            mask = (pred_resized.squeeze().cpu().numpy() > threshold).astype(np.uint8)
            masks.append(mask)
        
        return masks
    
    def visualize_prediction(self,
                             rgb_image: np.ndarray,
                             mask: np.ndarray,
                             save_path: Optional[str] = None,
                             alpha: float = 0.5):
        """
        可视化预测结果
        
        Args:
            rgb_image: (H, W, 3) RGB图像
            mask: (H, W) 分割掩码
            save_path: 保存路径（可选）
            alpha: 叠加透明度
        """
        fig, axes = plt.subplots(1, 3, figsize=(15, 5))
        
        # 原始图像
        axes[0].imshow(rgb_image)
        axes[0].set_title('Original Image')
        axes[0].axis('off')
        
        # 分割掩码
        axes[1].imshow(mask, cmap='gray')
        axes[1].set_title('Segmentation Mask')
        axes[1].axis('off')
        
        # 叠加显示
        overlay = rgb_image.copy()
        mask_colored = np.zeros_like(rgb_image)
        mask_colored[..., 0] = mask * 255  # 红色通道
        overlay = overlay * (1 - alpha * mask[..., np.newaxis]) + mask_colored * alpha
        axes[2].imshow(overlay.astype(np.uint8))
        axes[2].set_title('Overlay')
        axes[2].axis('off')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            print(f"已保存可视化结果: {save_path}")
        else:
            plt.show()
        
        plt.close()
    
    def compute_metrics(self,
                        pred_mask: np.ndarray,
                        gt_mask: np.ndarray) -> Dict:
        """
        计算评估指标
        
        Args:
            pred_mask: (H, W) 预测掩码
            gt_mask: (H, W) 真实标注
        Returns:
            metrics: 指标字典
        """
        from utils.metrics import SegmentationMetrics
        
        metrics_calculator = SegmentationMetrics()
        
        pred_tensor = torch.from_numpy(pred_mask).float()
        gt_tensor = torch.from_numpy(gt_mask).float()
        
        dice = metrics_calculator.dice_coefficient(pred_tensor, gt_tensor)
        iou = metrics_calculator.iou(pred_tensor, gt_tensor)
        hd95 = metrics_calculator.hausdorff_distance_95(pred_mask, gt_mask)
        precision = metrics_calculator.precision(pred_tensor, gt_tensor)
        recall = metrics_calculator.recall(pred_tensor, gt_tensor)
        specificity = metrics_calculator.specificity(pred_tensor, gt_tensor)
        
        return {
            'dice': dice.item(),
            'iou': iou.item(),
            'hd95': hd95,
            'precision': precision.item(),
            'recall': recall.item(),
            'specificity': specificity.item()
        }


def main():
    """主函数示例"""
    import argparse
    
    parser = argparse.ArgumentParser(description='心脏消融靶区分割推理')
    parser.add_argument('--checkpoint', type=str, required=True,
                       help='模型检查点路径')
    parser.add_argument('--image', type=str, required=True,
                       help='RGB图像路径')
    parser.add_argument('--prior', type=str, default=None,
                       help='CT/MRI先验图像路径')
    parser.add_argument('--output', type=str, default=None,
                       help='输出掩码路径')
    parser.add_argument('--visualize', action='store_true',
                       help='可视化预测结果')
    parser.add_argument('--threshold', type=float, default=0.5,
                       help='分割阈值')
    
    args = parser.parse_args()
    
    # 创建推理器
    inferencer = CardiacAblationInference(args.checkpoint)
    
    # 加载图像
    rgb_image = np.array(Image.open(args.image))
    prior_image = None
    if args.prior:
        prior_image = np.array(Image.open(args.prior))
    
    # 预测
    print(f"正在预测: {args.image}")
    mask = inferencer.predict(rgb_image, prior_image, args.threshold)
    
    # 计算靶区面积
    area = np.sum(mask)
    print(f"靶区像素数: {area}")
    
    # 保存结果
    if args.output:
        mask_image = Image.fromarray(mask * 255)
        mask_image.save(args.output)
        print(f"已保存掩码: {args.output}")
    
    # 可视化
    if args.visualize:
        visualize_path = args.output.replace('.png', '_visualize.png') if args.output else None
        inferencer.visualize_prediction(rgb_image, mask, visualize_path)


if __name__ == "__main__":
    main()
