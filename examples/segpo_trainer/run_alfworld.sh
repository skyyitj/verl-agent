#!/bin/bash
set -x

# ===========================
# AMD MI308X（ROCm）- vLLM rollout + SegPO 训练
#
# 前置：conda 环境中为 ROCm 版 PyTorch + ROCm 版 vLLM（含 _rocm_C*.so）。
#      验证：bash scripts/verify_rocm_training_env.sh
#
# 用法（仓库根目录下）：
#   bash examples/segpo_trainer/run_alfworld.sh
#   bash examples/segpo_trainer/run_alfworld.sh vllm
# ===========================

ENGINE=${1:-vllm}

# 从任意目录执行时，切到 verl-agent 仓库根目录
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${SCRIPT_DIR}/../.." || { echo "无法进入仓库根目录"; exit 1; }

# AMD ROCm
unset ROCR_VISIBLE_DEVICES
export HIP_VISIBLE_DEVICES=0,1,2,3
export GPU_DEVICE_ORDINAL=0,1,2,3
export ROCM_PATH=${ROCM_PATH:-/opt/rocm}
export RAY_DASHBOARD_HOST=0.0.0.0
export HF_ENDPOINT=https://hf-mirror.com
export PYTHONDONTWRITEBYTECODE=1
export RAY_event_stats_print_interval_ms=0
export RAY_ENABLE_EXPORT_API_WRITE=0
# Ray worker 也需能加载 torch/ROCm 与 vLLM 扩展
TORCH_LIB=$(python3 -c "import torch, os; print(os.path.join(os.path.dirname(torch.__file__), 'lib'))")
export LD_LIBRARY_PATH="${TORCH_LIB}:/opt/rocm/lib:${LD_LIBRARY_PATH:-}"
export LIBRARY_PATH="/opt/rocm/lib:${LIBRARY_PATH:-}"

# vLLM on ROCm
export VLLM_USE_ROCM=1
export VLLM_USE_TRITON_FLASH_ATTN=0
export VLLM_ATTENTION_BACKEND=FLASH_ATTN
export VLLM_USE_V1=1

# Network / NCCL
export NCCL_SOCKET_IFNAME=eth0
export NCCL_IB_DISABLE=1
export NCCL_DEBUG=WARN
export HSA_FORCE_FINE_GRAIN_PCIE=1

# SwanLab 训练指标追踪
export SWANLAB_API_KEY=RtGzxL8LB3EZAKNUuQaiR
export SWANLAB_MODE=cloud

export RAY_ACCEL_ENV_VAR_OVERRIDE_ON_ZERO=0

python3 -m ray stop --force 2>/dev/null || true
sleep 2

num_cpus_per_env_worker=0.1

train_data_size=16
val_data_size=128
group_size=8
n_gpus=4
ppo_mini_batch_size=128
ppo_micro_batch_size_per_gpu=32
mode="mean_std_norm" # "mean_norm" or "mean_std_norm"

# SegPO-specific hyperparameters
traj_advantage_w=1.0    # α: weight for trajectory-level advantage
segment_advantage_w=1.0 # β: weight for segment-level advantage
lambda_0=0.5            # base blending coefficient for local vs tail returns

MODEL_PATH="/home/yitianjiao.ytj/.cache/huggingface/hub/models--Qwen--Qwen2.5-1.5B-Instruct/snapshots/989aa7980e4cf806f80c7fef2b1adb7bc71aa306"
TRAIN_DATA="$HOME/data/verl-agent/text/train.parquet"
VAL_DATA="$HOME/data/verl-agent/text/test.parquet"

if [ ! -d "$MODEL_PATH" ]; then
    echo "Error: Model path not found: $MODEL_PATH"
    exit 1
fi

echo "Preparing data (train_size=$train_data_size, val_size=$val_data_size)..."
python3 -m examples.data_preprocess.prepare \
    --mode 'text' \
    --train_data_size $train_data_size \
    --val_data_size $val_data_size

if [ ! -f "$TRAIN_DATA" ] || [ ! -f "$VAL_DATA" ]; then
    echo "Error: Data preparation failed, files not found"
    exit 1
fi

python3 -m verl.trainer.main_ppo \
    algorithm.adv_estimator=segpo \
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
    actor_rollout_ref.model.use_remove_padding=True \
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
    actor_rollout_ref.rollout.gpu_memory_utilization=0.5 \
    actor_rollout_ref.rollout.enable_chunked_prefill=False \
    actor_rollout_ref.rollout.enforce_eager=True \
    +actor_rollout_ref.model.override_config.attn_implementation=eager \
    actor_rollout_ref.rollout.free_cache_engine=False \
    actor_rollout_ref.rollout.val_kwargs.temperature=0.4 \
    actor_rollout_ref.rollout.val_kwargs.do_sample=True \
    actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=$ppo_micro_batch_size_per_gpu \
    actor_rollout_ref.ref.fsdp_config.param_offload=False \
    actor_rollout_ref.actor.use_invalid_action_penalty=True \
    actor_rollout_ref.actor.invalid_action_penalty_coef=0.1 \
    algorithm.use_kl_in_reward=False \
    algorithm.gamma=0.95 \
    algorithm.segpo.traj_advantage_w=$traj_advantage_w \
    algorithm.segpo.segment_advantage_w=$segment_advantage_w \
    algorithm.segpo.lambda_0=$lambda_0 \
    algorithm.segpo.mode=$mode \
    env.env_name=alfworld/AlfredTWEnv \
    env.seed=0 \
    env.max_steps=50 \
    env.rollout.n=$group_size \
    env.resources_per_worker.num_cpus=$num_cpus_per_env_worker \
    trainer.critic_warmup=0 \
    trainer.logger=['swanlab','console'] \
    trainer.default_local_dir='/root/checkpoints/verl_agent_alfworld_amd/segpo_qwen2.5_1.5b_rocm702_vllm' \
    trainer.project_name='verl_agent_alfworld_amd' \
    trainer.experiment_name='segpo_qwen2.5_1.5b_rocm702_vllm' \
    trainer.n_gpus_per_node=$n_gpus \
    trainer.nnodes=1 \
    trainer.rollout_data_dir=$HOME/data/verl-agent/rollout_logs_segpo \
    trainer.save_freq=30 \
    trainer.test_freq=10 \
    trainer.total_epochs=150 \
    trainer.val_before_train=True $@
