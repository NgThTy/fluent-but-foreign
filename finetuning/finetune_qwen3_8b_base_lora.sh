#!/bin/bash

TRAIN_DATASET="${TRAIN_DATASET:-culture-focused-instruction-data}"

echo "Starting training at $(date)"
echo "Running on host: $(hostname)"
echo "GPU info:"
nvidia-smi --query-gpu=name,memory.total,memory.free --format=csv,noheader,nounits || echo "No GPU detected"

# Set environment variables
export NUM_GPUS=2
export PROJECT_PATH="<fill in your project path here>"
export OUTPUT_PATH="<fill in your output path here>"
export HF_DATASETS_CACHE="<fill in your Hugging Face datasets cache path here>"
export PER_DEVICE_TRAIN_BATCH_SIZE=2
export GRADIENT_ACCUMULATION_STEPS=32
export WANDB_ENTITY="<fill in your wandb entity here>"
export WANDB_PROJECT="<fill in your wandb project name here>"

echo "Finetuning script started..."

accelerate launch \
    --mixed_precision bf16 \
    --num_machines 1 \
    --num_processes $NUM_GPUS \
    --dynamo_backend no \
    --use_deepspeed \
    --deepspeed_config_file "${PROJECT_PATH}/configs/ds_configs/stage2_accelerate.conf" \
    --deepspeed_multinode_launcher standard \
    ${PROJECT_PATH}/open_instruct/finetune.py \
    --exp_name qwen3_8b_base_lora_sft \
    --model_name_or_path Qwen/Qwen3-8B-Base \
    --model_revision main \
    --tokenizer_name Qwen/Qwen3-8B-Base \
    --tokenizer_revision main \
    --do_not_randomize_output_dir \
    --output_dir ${OUTPUT_PATH} \
    --chat_template tulu \
    --dataset_mixer_list "$TRAIN_DATASET" 1.0 \
    --dataset_local_cache_dir ${HF_DATASETS_CACHE} \
    --max_seq_length 4096 \
    --per_device_train_batch_size ${PER_DEVICE_TRAIN_BATCH_SIZE} \
    --gradient_accumulation_steps ${GRADIENT_ACCUMULATION_STEPS} \
    --learning_rate 5e-06 \
    --lr_scheduler_type linear \
    --warmup_ratio 0.03 \
    --weight_decay 0.0 \
    --num_train_epochs 1 \
    --seed 8 \
    --report_to wandb \
    --wandb_entity ${WANDB_ENTITY} \
    --wandb_project_name ${WANDB_PROJECT} \
    --with_tracking \
    --logging_steps 1 \
    --packing \
    --use_lora \
    --lora_rank 16 \
    --lora_alpha 32 \
    --lora_dropout 0.05 \
    --gradient_checkpointing \
    --checkpointing_steps 200 \
    --keep_last_n_checkpoints 1
#   --preprocessing_num_workers 8 \
#   --use_slow_tokenizer \

python ${PROJECT_PATH}/open_instruct/merge_lora.py \
    --base_model_name_or_path Qwen/Qwen3-8B-Base \
    --lora_model_name_or_path ${OUTPUT_PATH} \
    --output_dir output/SEA-Instruct-Qwen3-8B-Base-lora_merged/ \
    --save_tokenizer

echo "Finetuning ended..."