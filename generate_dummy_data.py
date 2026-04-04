"""
生成模拟数据用于测试训练流程
"""

import os
import numpy as np
from PIL import Image
from typing import Tuple


def generate_dummy_cardiac_image(size: int = 512) -> np.ndarray:
    """生成模拟心脏图像"""
    # 创建黑色背景
    image = np.zeros((size, size, 3), dtype=np.uint8)
    
    # 添加心脏形状（椭圆形）
    center_x, center_y = size // 2, size // 2
    for y in range(size):
        for x in range(size):
            # 椭圆方程
            dx = x - center_x
            dy = y - center_y
            if (dx**2) / (size**2 * 0.16) + (dy**2) / (size**2 * 0.12) <= 1:
                # 添加一些纹理
                noise = np.random.randint(30, 60)
                image[y, x] = [80 + noise, 40 + noise//2, 40 + noise//2]
    
    # 添加血管（模拟肺静脉）
    for i in range(4):
        angle = i * 90
        start_x = center_x + int(size * 0.2 * np.cos(np.radians(angle)))
        start_y = center_y + int(size * 0.15 * np.sin(np.radians(angle)))
        for j in range(30):
            x = start_x + int(j * 5 * np.cos(np.radians(angle)))
            y = start_y + int(j * 5 * np.sin(np.radians(angle)))
            if 0 <= x < size and 0 <= y < size:
                radius = 8
                for dy in range(-radius, radius+1):
                    for dx in range(-radius, radius+1):
                        if dx**2 + dy**2 <= radius**2:
                            nx, ny = x + dx, y + dy
                            if 0 <= nx < size and 0 <= ny < size:
                                image[ny, nx] = [100, 50, 50]
    
    return image


def generate_dummy_target_mask(size: int = 512) -> np.ndarray:
    """生成模拟靶区掩码"""
    mask = np.zeros((size, size), dtype=np.uint8)
    
    center_x, center_y = size // 2, size // 2
    
    # 创建不规则靶区形状
    for y in range(size):
        for x in range(size):
            dx = x - center_x
            dy = y - center_y
            
            # 添加一些随机性
            random_offset = np.random.randn() * 10
            
            if (dx**2) / (size**2 * 0.04) + (dy**2) / (size**2 * 0.03) + random_offset * 0.01 <= 1:
                mask[y, x] = 255
    
    return mask


def generate_dummy_prior_image(size: int = 512) -> np.ndarray:
    """生成模拟CT/MRI先验图像"""
    # 创建灰度图像
    image = np.zeros((size, size, 3), dtype=np.uint8)
    
    center_x, center_y = size // 2, size // 2
    
    for y in range(size):
        for x in range(size):
            dx = x - center_x
            dy = y - center_y
            
            # 左心房区域（较亮）
            if (dx**2) / (size**2 * 0.16) + (dy**2) / (size**2 * 0.12) <= 1:
                intensity = np.random.randint(120, 160)
                image[y, x] = [intensity, intensity, intensity]
            
            # 血管区域（更亮）
            elif (dx**2 + dy**2) <= (size * 0.3)**2:
                intensity = np.random.randint(80, 110)
                image[y, x] = [intensity, intensity, intensity]
    
    return image


def generate_dummy_dataset(data_root: str,
                           num_train: int = 100,
                           num_val: int = 20,
                           image_size: int = 256,
                           use_prior: bool = True):
    """
    生成模拟数据集
    
    Args:
        data_root: 数据集根目录
        num_train: 训练样本数
        num_val: 验证样本数
        image_size: 图像大小
        use_prior: 是否生成先验图像
    """
    print("=" * 80)
    print("生成模拟心脏消融靶区数据集")
    print("=" * 80)
    
    # 创建目录结构
    splits = ['train', 'val']
    num_samples = {'train': num_train, 'val': num_val}
    
    for split in splits:
        os.makedirs(os.path.join(data_root, 'images', split), exist_ok=True)
        os.makedirs(os.path.join(data_root, 'masks', split), exist_ok=True)
        if use_prior:
            os.makedirs(os.path.join(data_root, 'priors', split), exist_ok=True)
    
    # 生成样本
    for split in splits:
        print(f"\n生成 {split} 集 ({num_samples[split]} 个样本)...")
        
        for i in range(num_samples[split]):
            # 生成图像
            image = generate_dummy_cardiac_image(image_size)
            mask = generate_dummy_target_mask(image_size)
            
            if use_prior:
                prior = generate_dummy_prior_image(image_size)
            
            # 保存文件
            filename = f"sample_{i:04d}.png"
            
            Image.fromarray(image).save(
                os.path.join(data_root, 'images', split, filename)
            )
            Image.fromarray(mask).save(
                os.path.join(data_root, 'masks', split, filename)
            )
            
            if use_prior:
                Image.fromarray(prior).save(
                    os.path.join(data_root, 'priors', split, filename)
                )
            
            if (i + 1) % 20 == 0:
                print(f"  已生成 {i+1}/{num_samples[split]} 个样本")
    
    # 创建README
    readme_content = """# 模拟心脏消融靶区数据集

这是用于测试训练流程的模拟数据集。

## 数据集结构
```
data/
├── images/
│   ├── train/      # 训练图像
│   └── val/        # 验证图像
├── masks/
│   ├── train/      # 训练掩码
│   └── val/        # 验证掩码
└── priors/        # CT/MRI先验图像（可选）
    ├── train/
    └── val/
```

## 图像信息
- 图像大小: {size}x{size}
- 通道数: RGB (3通道)
- 掩码: 二值掩码 (1通道)
- 先验: RGB (3通道，灰度图像)

## 使用方法
```bash
python run_training.py --data_root ./data --batch_size 8 --epochs 50
```
""".format(size=image_size)
    
    with open(os.path.join(data_root, 'README.md'), 'w') as f:
        f.write(readme_content)
    
    print("\n" + "=" * 80)
    print("模拟数据集生成完成！")
    print(f"数据集路径: {os.path.abspath(data_root)}")
    print(f"训练样本: {num_train}")
    print(f"验证样本: {num_val}")
    print(f"图像大小: {image_size}x{image_size}")
    print("\n现在可以运行训练:")
    print(f"  python run_training.py --data_root {data_root} --batch_size 8 --epochs 50")
    print("=" * 80)


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description='生成模拟数据集')
    parser.add_argument('--data_root', type=str, default='./data',
                       help='数据集根目录')
    parser.add_argument('--num_train', type=int, default=100,
                       help='训练样本数')
    parser.add_argument('--num_val', type=int, default=20,
                       help='验证样本数')
    parser.add_argument('--image_size', type=int, default=256,
                       help='图像大小')
    parser.add_argument('--use_prior', action='store_true', default=True,
                       help='生成先验图像')
    
    args = parser.parse_args()
    
    generate_dummy_dataset(
        data_root=args.data_root,
        num_train=args.num_train,
        num_val=args.num_val,
        image_size=args.image_size,
        use_prior=args.use_prior
    )
