#!/bin/bash

# GPU训练监控脚本

echo "======================================"
echo "GPU训练监控"
echo "======================================"
echo ""
echo "GPU状态:"
nvidia-smi --query-gpu=memory.used,memory.total,utilization.gpu,temperature.gpu --format=csv,noheader,nounits | awk '{printf "  显存: %s/%s MiB  利用率: %s%%  温度: %s°C\n", $1, $2, $3, $4}'
echo ""
echo "训练进程:"
ps aux | grep "train_gpu.py" | grep -v grep | awk '{printf "  PID: %s  CPU: %s%%  MEM: %s%%  Time: %s\n", $2, $3, $4, $10}'
echo ""
echo "训练进度 (最后10行):"
tail -10 /workspace/cardiac_ablation_segmentation/gpu_train.log | grep -E "Epoch [0-9]+/|Train Loss:|Val Dice:"
echo ""
echo "检查点文件:"
ls -lh /workspace/cardiac_ablation_segmentation/checkpoints_gpu/*.pth 2>/dev/null | awk '{printf "  %s  (%s)\n", $9, $5}'
echo "======================================"
