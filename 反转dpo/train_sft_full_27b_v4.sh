#!/bin/bash

LOG="/data/flux/zhangruizhi/Agent数据集/反转dpo/train_sft_full_27b_v4.log"

if [ -z "${SFT_INNER}" ]; then
  SFT_INNER=1 nohup bash "$0" > "${LOG}" 2>&1 &
  echo "已后台启动 27B 全参 SFT（v4），pid $! ，日志 ${LOG}"
  exit 0
fi

cd /data/flux/zhangruizhi/LlamaFactory
set -e
export PATH="/root/miniconda3/envs/py311/bin:${PATH}"
export CUDA_VISIBLE_DEVICES=0,1,2,3
export FORCE_TORCHRUN=1
export NPROC_PER_NODE=4

llamafactory-cli train \
    --model_name_or_path /data/flux/model/Qwen/Qwen3.8-27B-FP8 \
    --trust_remote_code \
    --stage sft \
    --do_train \
    --finetuning_type full \
    --deepspeed examples/deepspeed/ds_z3_offload_config.json \
    --dataset sft_reversal_v4_chosen \
    --template qwen3_8 \
    --enable_thinking false \
    --cutoff_len 2048 \
    --max_samples 10000 \
    --preprocessing_num_workers 16 \
    --dataloader_num_workers 4 \
    --output_dir /data/flux/zhangruizhi/Agent数据集/反转dpo/saves/qwen3_8_27b/full/sft_v4 \
    --logging_steps 5 \
    --save_steps 100 \
    --plot_loss \
    --overwrite_output_dir \
    --save_only_model true \
    --report_to none \
    --per_device_train_batch_size 1 \
    --gradient_accumulation_steps 4 \
    --learning_rate 1e-5 \
    --num_train_epochs 3.0 \
    --lr_scheduler_type cosine \
    --warmup_ratio 0.1 \
    --bf16 \
    --ddp_timeout 180000000
