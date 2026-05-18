#!/bin/bash

# ============================================
# ResKV: Deviation-based KV Cache Compression
# ============================================

# Set PyTorch library path
export LD_LIBRARY_PATH=/home/vipuser/miniconda3/envs/kv/lib/python3.10/site-packages/torch/lib:$LD_LIBRARY_PATH

# ============================================
# Path Configuration (MODIFY THESE PATHS)
# ============================================
# Model path - Update to your model location
# MODEL_PATH="/root/Llama-3.1-8B-Instruct"
MODEL_PATH="/root/Mistral-7B-Instruct-v0.2"
# 
# Dataset path - Update to your dataset location
DATASET_PATH="/root/LongBench"

# GPU device ID
GPU_ID=0

# ============================================
# ResKV Experiment Configuration
# ============================================
# Budget: 每层保留的 KV 数量
budget_scopes=(128)

# Chunk size: 最佳值为 1（经过实验验证）
chunk_size_scopes=(1)

enable_dynamic_budget=true

# Window size: 观察窗口大小（默认 32）（经过实验验证）
window_size=32

# Mode: 固定为 reskv
Mode=(reskv)

for budget in ${budget_scopes[@]}; do
    for chunk_size in ${chunk_size_scopes[@]}; do
        for mode in ${Mode[@]}; do
            echo "=========================================="
            echo "ResKV Experiment"
            echo "Budget: $budget, Chunk Size: $chunk_size"
            echo "=========================================="
        
            CUDA_VISIBLE_DEVICES=$GPU_ID python pred.py -m $MODEL_PATH \
                --max_length 64000 \
                --dataset $DATASET_PATH \
                --mode $mode \
                --budget $budget \
                --chunk_size $chunk_size \
                --window_size $window_size \
                --pyram \
                --out_name "$mode"_LLaMA-3-8B_"$budget"_chunk_"$chunk_size" \
                --dataset_name_list "qasper"
        done
    done
done

python eval.py