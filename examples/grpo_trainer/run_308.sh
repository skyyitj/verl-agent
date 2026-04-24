#!/bin/bash
set -x

# ===========================
# AMD MI308X Optimized Script
# ===========================

ENGINE=${1:-hf}

# AMD ROCm Environment Variables
unset ROCR_VISIBLE_DEVICES
export HIP_VISIBLE_DEVICES=0,1,2,3
export GPU_DEVICE_ORDINAL=0,1,2,3

export HF_ENDPOINT=https://hf-mirror.com
# ROCm compatibility: flash_attn not compatible with current ROCm, use SDPA
export TRANSFORMERS_NO_FLASH_ATTN=1
export VLLM_USE_TRITON_FLASH_ATTN=0
export DISABLE_FLASH_ATTN=1

# vLLM is not usable on this ROCm version:
#   V1 requires hsa_amd_memory_get_preferred_copy_engine (missing in libamdhip64.so.7)
#   V0 is not supported by the installed vLLM version
# Using HF rollout engine instead (ENGINE=hf).
export VLLM_USE_ROCM=1

# Network / NCCL
export NCCL_SOCKET_IFNAME=eth0
export NCCL_IB_DISABLE=1
export NCCL_DEBUG=WARN
export HSA_FORCE_FINE_GRAIN_PCIE=1

# Ray: Don't override GPU visibility for num_gpus=0 actors
export RAY_ACCEL_ENV_VAR_OVERRIDE_ON_ZERO=0

# Clean up any leftover Ray processes
python3 -m ray stop --force 2>/dev/null || true
sleep 2

# Resource allocation
num_cpus_per_env_worker=0.1

# Training configuration
# With 4 GPUs (HF engine, FSDP data-parallel across all GPUs):
#   normalized ppo_mini_batch_size = ppo_mini_batch_size / n_gpus
#   must be divisible by ppo_micro_batch_size_per_gpu
#   => ppo_mini_batch_size >= n_gpus * ppo_micro_batch_size_per_gpu = 4 * 8 = 32
train_data_size=16
val_data_size=16
group_size=4
n_gpus=4
ppo_mini_batch_size=32
ppo_micro_batch_size_per_gpu=8

# Model and data paths
MODEL_PATH="/home/yitianjiao.ytj/.cache/huggingface/hub/models--Qwen--Qwen2.5-1.5B-Instruct/snapshots/989aa7980e4cf806f80c7fef2b1adb7bc71aa306"
TRAIN_DATA="$HOME/data/verl-agent/text/train.parquet"
VAL_DATA="$HOME/data/verl-agent/text/test.parquet"

# Verify model path exists
if [ ! -d "$MODEL_PATH" ]; then
    echo "Error: Model path not found: $MODEL_PATH"
    exit 1
fi

# Data preparation: generate train/val parquet files
echo "Preparing data (train_size=$train_data_size, val_size=$val_data_size)..."
python3 -m examples.data_preprocess.prepare \
    --mode 'text' \
    --train_data_size $train_data_size \
    --val_data_size $val_data_size

# Verify data was generated successfully
if [ ! -f "$TRAIN_DATA" ] || [ ! -f "$VAL_DATA" ]; then
    echo "Error: Data preparation failed, files not found"
    exit 1
fi

# Launch training
python3 -m verl.trainer.main_ppo \
    algorithm.adv_estimator=grpo \
    data.train_files=$TRAIN_DATA \
    data.val_files=$VAL_DATA \
    data.train_batch_size=$train_data_size \
    data.val_batch_size=$val_data_size \
    data.max_prompt_length=2048 \
    data.max_response_length=512 \
    data.filter_overlong_prompts=True \
    data.truncation='error' \
    data.return_raw_chat=True \
    actor_rollout_ref.model.path=$MODEL_PATH \
    actor_rollout_ref.actor.optim.lr=1e-6 \
    actor_rollout_ref.model.use_remove_padding=False \
    actor_rollout_ref.actor.ppo_mini_batch_size=$ppo_mini_batch_size \
    actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=$ppo_micro_batch_size_per_gpu \
    actor_rollout_ref.actor.use_kl_loss=True \
    actor_rollout_ref.actor.kl_loss_coef=0.01 \
    actor_rollout_ref.actor.kl_loss_type=low_var_kl \
    actor_rollout_ref.model.enable_gradient_checkpointing=True \
    actor_rollout_ref.actor.fsdp_config.param_offload=False \
    actor_rollout_ref.actor.fsdp_config.optimizer_offload=False \
    actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=$ppo_micro_batch_size_per_gpu \
    actor_rollout_ref.rollout.tensor_model_parallel_size=1 \
    actor_rollout_ref.rollout.name=$ENGINE \
    actor_rollout_ref.rollout.gpu_memory_utilization=0.6 \
    actor_rollout_ref.rollout.enforce_eager=False \
    actor_rollout_ref.model.override_config.attn_implementation=sdpa \
    actor_rollout_ref.rollout.free_cache_engine=False \
    actor_rollout_ref.rollout.val_kwargs.temperature=0.4 \
    actor_rollout_ref.rollout.val_kwargs.do_sample=True \
    actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=$ppo_micro_batch_size_per_gpu \
    actor_rollout_ref.ref.fsdp_config.param_offload=True \
    actor_rollout_ref.actor.use_invalid_action_penalty=True \
    actor_rollout_ref.actor.invalid_action_penalty_coef=0.1 \
    algorithm.use_kl_in_reward=False \
    env.env_name=alfworld/AlfredTWEnv \
    env.seed=0 \
    env.max_steps=50 \
    env.rollout.n=$group_size \
    env.resources_per_worker.num_cpus=$num_cpus_per_env_worker \
    trainer.critic_warmup=0 \
    trainer.logger=['console'] \
    trainer.project_name='verl_agent_alfworld_amd' \
    trainer.experiment_name='grpo_qwen2.5_1.5b_mi308x' \
    trainer.n_gpus_per_node=$n_gpus \
    trainer.nnodes=1 \
    trainer.save_freq=-1 \
    trainer.test_freq=5 \
    trainer.total_epochs=150 \
    trainer.val_before_train=True $@
