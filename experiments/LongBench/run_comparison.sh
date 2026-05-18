#!/bin/bash

# ============================================
# ResKV vs InfoKV Comparison Experiment
# ============================================
# 
# This script runs both ResKV and InfoKV experiments for comparison.
# 
# ResKV: Deviation-based KV Cache Compression
#   - Uses geometric deviation of value vectors
#   - score(j) = A_j · ||V_j - O||_2
#
# InfoKV: Information Bottleneck based KV Cache Compression
#   - Uses distribution shift from information gain perspective
#   - score(j) = α_j · ||V_j - O_anchor||_2 with L∞-norm aggregation
# ============================================

# Set PyTorch library path
export LD_LIBRARY_PATH=/home/vipuser/miniconda3/envs/kv/lib/python3.10/site-packages/torch/lib:$LD_LIBRARY_PATH

# ============================================
# Path Configuration (MODIFY THESE PATHS)
# ============================================
MODEL_PATH="/root/Mistral-7B-Instruct-v0.2"
# MODEL_PATH="/root/Llama-3.1-8B-Instruct"

DATASET_PATH="/root/LongBench"
GPU_ID=0

# ============================================
# Experiment Configuration
# ============================================
budget_scopes=(128 256 512)
chunk_size=1
window_size=32
pyram_beta=20

# Dataset list for comparison
DATASET_LIST="qasper narrativeqa multifieldqa_en hotpotqa 2wikimqa musique gov_report qmsum multi_news trec triviaqa samsum passage_count passage_retrieval_en lcc repobench-p"

# ============================================
# Run ResKV Experiments
# ============================================
echo "============================================"
echo "Running ResKV Experiments"
echo "============================================"

for budget in ${budget_scopes[@]}; do
    echo ""
    echo "ResKV - Budget: $budget"
    
    CUDA_VISIBLE_DEVICES=$GPU_ID python pred.py -m $MODEL_PATH \
        --max_length 64000 \
        --dataset $DATASET_PATH \
        --mode reskv \
        --budget $budget \
        --chunk_size $chunk_size \
        --window_size $window_size \
        --pyram \
        --pyram_beta $pyram_beta \
        --out_name "reskv_Mistral-7B_${budget}_chunk_${chunk_size}" \
        --dataset_name_list $DATASET_LIST
done

# ============================================
# Run InfoKV Experiments
# ============================================
echo ""
echo "============================================"
echo "Running InfoKV Experiments"
echo "============================================"

for budget in ${budget_scopes[@]}; do
    echo ""
    echo "InfoKV - Budget: $budget"
    
    CUDA_VISIBLE_DEVICES=$GPU_ID python pred.py -m $MODEL_PATH \
        --max_length 64000 \
        --dataset $DATASET_PATH \
        --mode infokv \
        --budget $budget \
        --chunk_size $chunk_size \
        --window_size $window_size \
        --pyram \
        --pyram_beta $pyram_beta \
        --out_name "infokv_Mistral-7B_${budget}_chunk_${chunk_size}" \
        --dataset_name_list $DATASET_LIST
done

# ============================================
# Run Evaluation
# ============================================
echo ""
echo "============================================"
echo "Running Evaluation..."
echo "============================================"
python eval.py

echo ""
echo "Comparison experiments completed!"
echo "Results are saved in pred/ directory"
