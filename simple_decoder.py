"""
简化的解码器实现
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List


class SimpleDecoder(nn.Module):
    """简化的解码器"""
    
    def __init__(self):
        super().__init__()
        
        # 从2048开始逐层上采样
        self.up1 = nn.Sequential(
            nn.ConvTranspose2d(2048, 1024, kernel_size=2, stride=2),
            nn.BatchNorm2d(1024),
            nn.ReLU(inplace=True)
        )
        
        self.conv1 = nn.Sequential(
            nn.Conv2d(1024 + 1024, 512, 3, padding=1),
            nn.BatchNorm2d(512),
            nn.ReLU(inplace=True),
            nn.Conv2d(512, 512, 3, padding=1),
            nn.BatchNorm2d(512),
            nn.ReLU(inplace=True)
        )
        
        self.up2 = nn.Sequential(
            nn.ConvTranspose2d(512, 256, kernel_size=2, stride=2),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True)
        )
        
        self.conv2 = nn.Sequential(
            nn.Conv2d(256 + 512, 256, 3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.Conv2d(256, 128, 3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True)
        )
        
        self.up3 = nn.Sequential(
            nn.ConvTranspose2d(128, 64, kernel_size=2, stride=2),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True)
        )
        
        self.conv3 = nn.Sequential(
            nn.Conv2d(64 + 256, 64, 3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 32, 3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True)
        )
        
        # 最终分类
        self.classifier = nn.Conv2d(32, 1, 1)
        
        # 最终上采样到原始输入尺寸
        self.final_upsample = None
    
    def forward(self, features: List[torch.Tensor]) -> torch.Tensor:
        """
        Args:
            features: [feat1(256), feat2(512), feat3(1024), feat4(2048)]
        Returns:
            output: (B, 1, H, W)
        """
        feat1, feat2, feat3, feat4 = features
        B, C, H, W = feat1.shape
        input_size = (H * 4, W * 4)  # feat1是1/4分辨率，所以原始尺寸是4倍
        
        # 第一步上采样: 2048 -> 1024
        x = self.up1(feat4)
        if x.shape[2:] != feat3.shape[2:]:
            x = F.interpolate(x, size=feat3.shape[2:], mode='bilinear', align_corners=False)
        x = torch.cat([x, feat3], dim=1)
        x = self.conv1(x)
        
        # 第二步上采样: 512 -> 256
        x = self.up2(x)
        if x.shape[2:] != feat2.shape[2:]:
            x = F.interpolate(x, size=feat2.shape[2:], mode='bilinear', align_corners=False)
        x = torch.cat([x, feat2], dim=1)
        x = self.conv2(x)
        
        # 第三步上采样: 128 -> 64
        x = self.up3(x)
        if x.shape[2:] != feat1.shape[2:]:
            x = F.interpolate(x, size=feat1.shape[2:], mode='bilinear', align_corners=False)
        x = torch.cat([x, feat1], dim=1)
        x = self.conv3(x)
        
        # 分类
        output = self.classifier(x)
        
        # 上采样到原始输入尺寸
        output = F.interpolate(output, size=input_size, mode='bilinear', align_corners=False)
        
        return output


if __name__ == "__main__":
    # 测试
    decoder = SimpleDecoder()
    
    features = [
        torch.randn(2, 256, 64, 64),
        torch.randn(2, 512, 32, 32),
        torch.randn(2, 1024, 16, 16),
        torch.randn(2, 2048, 8, 8),
    ]
    
    output = decoder(features)
    print(f"输入特征: {[f.shape for f in features]}")
    print(f"输出形状: {output.shape}")
    print("测试通过！")
