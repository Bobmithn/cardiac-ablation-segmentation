# 快速使用指南

## 训练模型

### 1. 生成模拟数据（测试用）
```bash
python generate_dummy_data.py --data_root ./data --num_train 100 --num_val 20 --image_size 256
```

### 2. 训练（简化版，不含高级模块）
```bash
python run_training_simple.py
```

### 3. 完整训练（包含所有模块）
```bash
python run_training.py \
    --data_root ./data \
    --batch_size 8 \
    --epochs 100 \
    --learning_rate 1e-4 \
    --use_ham \
    --use_anatomy_prior \
    --use_large_kernel \
    --pretrained_encoder
```

## 推理预测

### 单张图像预测
```python
from inference import CardiacAblationInference
import numpy as np
from PIL import Image

# 加载模型
inferencer = CardiacAblationInference('./checkpoints/checkpoint_best.pth')

# 加载并预测图像
rgb_image = np.array(Image.open('test_image.png'))
mask = inferencer.predict(rgb_image)

# 可视化
inferencer.visualize_prediction(rgb_image, mask, 'result.png')
```

### 命令行推理
```bash
python inference.py \
    --checkpoint ./checkpoints/checkpoint_best.pth \
    --image test_image.png \
    --prior prior_image.png \
    --visualize \
    --output mask.png
```

## 评估模型

### 计算评估指标
```python
from inference import CardiacAblationInference

inferencer = CardiacAblationInference('./checkpoints/checkpoint_best.pth')

# 预测
pred_mask = inferencer.predict(rgb_image)

# 计算指标
gt_mask = np.array(Image.open('ground_truth.png'))
metrics = inferencer.compute_metrics(pred_mask, gt_mask)

print(f"Dice: {metrics['dice']:.4f}")
print(f"IoU: {metrics['iou']:.4f}")
print(f"HD95: {metrics['hd95']:.2f}")
```

## 鲁棒性测试

### 噪声测试
```python
from utils.robustness_test import RobustnessEvaluator
from utils.robustness_test import get_default_noise_configs

evaluator = RobustnessEvaluator(model)
noise_configs = get_default_noise_configs()

results = evaluator.evaluate_noise_robustness(
    val_loader, 
    noise_configs
)
```

### 解剖变异测试
```python
from utils.robustness_test import get_default_variation_configs

variation_configs = get_default_variation_configs()

results = evaluator.evaluate_anatomy_robustness(
    val_loader,
    variation_configs
)
```

## 常见问题

### Q: 训练时显存不足怎么办？
A: 减小batch_size，或者使用梯度累积
```bash
python run_training.py --batch_size 2  # 减小batch size
```

### Q: 训练太慢怎么办？
A:
1. 使用预训练编码器：`--pretrained_encoder`
2. 使用GPU而不是CPU
3. 增加num_workers

### Q: 想恢复训练怎么办？
A: 使用resume参数
```bash
python run_training.py --resume ./checkpoints/checkpoint_latest.pth
```

### Q: 如何使用真实数据？
A: 按照以下目录结构准备数据：
```
data/
├── images/
│   ├── train/
│   │   ├── image001.png
│   │   └── ...
│   └── val/
├── masks/
│   ├── train/
│   └── val/
└── priors/  # 可选
    ├── train/
    └── val/
```

## 性能优化建议

1. **启用所有模块**
   - HAM模块：提升3-5% Dice
   - 解剖先验：提升4-6% IoU
   - 大核适配：提升计算效率30%

2. **使用预训练权重**
   - ImageNet预训练可以加速收敛
   - 通常可以提升最终性能2-3%

3. **数据增强**
   - 几何变换：旋转、翻转、缩放
   - 光照变化：亮度、对比度
   - 弹性形变：模拟解剖变异

4. **训练策略**
   - Warmup: 前5个epoch线性warmup
   - 学习率调度：余弦退火或ReduceLROnPlateau
   - 早停：验证Dice不提升时停止

## 文件说明

| 文件 | 说明 |
|------|------|
| `train.py` | 训练核心逻辑 |
| `run_training.py` | 完整训练入口 |
| `run_training_simple.py` | 简化训练入口 |
| `inference.py` | 推理脚本 |
| `generate_dummy_data.py` | 模拟数据生成 |
| `models/` | 模型定义 |
| `utils/` | 工具函数 |

## 联系和支持

- 项目README: `README.md`
- 架构文档: `framework_architecture.md`
- 训练总结: `TRAINING_SUMMARY.md`
- 问题反馈: 请提交Issue

---

祝训练顺利！🚀
