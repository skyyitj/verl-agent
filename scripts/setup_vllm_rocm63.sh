#!/bin/bash
set -euo pipefail

# ============================================================
# 新建 conda 环境：vLLM（ROCm）+ PyTorch（ROCm）
#
# 重要：必须先装 ROCm 版 torch，再装 vLLM；不要用 PyPI 默认 CUDA 版 vLLM。
#
# 官方 ROCm wheel 目录（带 _rocm_C，非 libcudart）：
#   https://wheels.vllm.ai/rocm/vllm/
#
# 示例 wheel（目录里常见这一款）：
#   vllm-0.19.0+rocm721-cp312-cp312-manylinux_2_35_x86_64.whl
# 含义：vLLM 0.19.0、针对 ROCm 7.2.1 编译、仅 Python 3.12（cp312）、glibc manylinux_2_35。
# 因此需：conda 用 python=3.12；节点 /opt/rocm 与驱动需与 rocm721 兼容（若整机仍是 6.3 runtime，
# 该 wheel 可能无法加载，需换带 rocm63 的 wheel 或升级节点 ROCm）。
#
# 一键示例（与上述 wheel 对齐）：
#   export ENV_NAME=verl-vllm
#   export PYTHON_VER=3.12
#   export ROCM_VER=7.2
#   export VLLM_WHEEL_URL='https://wheels.vllm.ai/rocm/vllm/vllm-0.19.0+rocm721-cp312-cp312-manylinux_2_35_x86_64.whl'
#   bash scripts/setup_vllm_rocm63.sh
#   conda activate verl-vllm
#   bash scripts/verify_rocm_training_env.sh
#
# 仍用 ROCm 6.3 节点时保持默认即可（PYTHON 3.10 + ROCM_VER=6.3），并选用目录里 *rocm6* + *cp310* 的 wheel。
# ============================================================

ENV_NAME="${ENV_NAME:-verl-vllm}"
PYTHON_VER="${PYTHON_VER:-3.10}"
ROCM_VER="${ROCM_VER:-6.3}"
TORCH_ROCM_INDEX="https://download.pytorch.org/whl/rocm${ROCM_VER}"
# 官方 ROCm vLLM 索引（见 https://wheels.vllm.ai/rocm/vllm/ ）
VLLM_ROCM_EXTRA_INDEX="${VLLM_ROCM_EXTRA_INDEX:-https://wheels.vllm.ai/rocm/vllm/}"
export TORCH_ROCM_INDEX

abort_if_not_rocm_torch() {
  python - <<'PY'
import torch
v = torch.__version__.lower()
hip = torch.version.hip
if hip is None and "rocm" not in v:
    raise SystemExit(
        "错误：当前不是 ROCm 版 PyTorch。\n"
        f"  torch.__version__={torch.__version__!r}, hip={hip!r}\n"
        "请执行：pip uninstall -y torch torchvision torchaudio && "
        f"pip install torch --index-url {__import__('os').environ.get('TORCH_ROCM_INDEX','https://download.pytorch.org/whl/rocm6.3')}"
    )
print("OK: PyTorch 为 ROCm 构建，hip =", hip)
PY
}

echo "=== Step 1: 创建 conda 环境 ==="
conda create -n "$ENV_NAME" "python=$PYTHON_VER" -y
# shellcheck disable=SC1091
eval "$(conda shell.bash hook)"
conda activate "$ENV_NAME"

echo "=== Step 2: 仅安装 PyTorch (ROCm ${ROCM_VER})，禁止默认 PyPI 拉 CUDA 包 ==="
pip uninstall -y torch torchvision torchaudio 2>/dev/null || true
pip install "torch==2.8.0" --index-url "$TORCH_ROCM_INDEX" --force-reinstall
abort_if_not_rocm_torch

echo "=== Step 3: 安装 vLLM（官方 ROCm wheel，见 wheels.vllm.ai）==="
pip uninstall -y vllm 2>/dev/null || true
# PyPI 默认是 CUDA 版；必须从 https://wheels.vllm.ai/rocm/vllm/ 装，或设置 VLLM_WHEEL_URL 指向具体 .whl。
if [ -n "${VLLM_WHEEL_URL:-}" ]; then
  echo "使用 VLLM_WHEEL_URL: $VLLM_WHEEL_URL"
  pip install --no-cache-dir "$VLLM_WHEEL_URL"
else
  echo "从 extra-index 安装（若解析失败请打开目录选匹配你 Python/ROCm 的 wheel，再设 VLLM_WHEEL_URL）:"
  echo "  $VLLM_ROCM_EXTRA_INDEX"
  # 不要用 PyPI 作为 vLLM 主索引，避免拉到 CUDA 包：仅 extra-index + 不指定版本时 pip 仍可能从 PyPI 取依赖，故显式禁止从默认装 vllm 的 trick：
  # 使用 pip install vllm --extra-index-url ... 时 pip 会合并索引；若 wheels 上有匹配 tag 的 vllm，会选 rocm wheel。
  pip install --no-cache-dir "vllm" --extra-index-url "$VLLM_ROCM_EXTRA_INDEX" || {
    echo ""
    echo "自动安装失败。请浏览器打开: ${VLLM_ROCM_EXTRA_INDEX}"
    echo "选择与你的 Python (cp310/cp312) 和 ROCm (rocm63/rocm721/...) 一致的 .whl，然后:"
    echo "  export VLLM_WHEEL_URL='https://wheels.vllm.ai/rocm/vllm/<文件名>.whl'"
    echo "  pip install \"\$VLLM_WHEEL_URL\""
    exit 1
  }
fi

python - <<'PY'
import glob
import os
import sys

import vllm

base = os.path.dirname(vllm.__file__)
rocm = glob.glob(os.path.join(base, "_rocm_C*.so"))
if not rocm:
    print(
        "错误：当前 vLLM 不是 ROCm 构建（未找到 _rocm_C*.so）。\n"
        "典型表现：import vllm._C 报 libcudart.so / libcuda.so。\n"
        "请向平台索取与 ROCm 6.3 匹配的 vLLM wheel，或按 vLLM 官方文档在 ROCm 上源码编译安装。\n"
        f"当前 vllm 路径: {base}\n"
        f"当前版本: {vllm.__version__}"
    )
    sys.exit(1)
print("OK: 检测到 ROCm vLLM 扩展:", os.path.basename(rocm[0]))
PY

echo "=== Step 4: 安装 verl（先不要 [vllm] extra，避免 pip 升级成 CUDA torch）==="
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$REPO_ROOT"
pip install -e .

echo "=== Step 5: 再次钉死 ROCm torch（防止被其它依赖覆盖）==="
pip install "torch==2.8.0" --index-url "$TORCH_ROCM_INDEX" --force-reinstall
abort_if_not_rocm_torch

echo "=== Step 6: 补齐 vLLM 相关 Python 依赖（不指定 torch）==="
pip install "tensordict>=0.8.0,<=0.10.0,!=0.9.0"

echo "=== Step 7: 可选 GPU extras（flash-attn 失败可忽略，训练用 sdpa）==="
pip install liger-kernel || true
pip install flash-attn --no-build-isolation --no-cache-dir || {
  echo "WARN: flash-attn 未安装成功，可用 actor_rollout_ref.model.override_config.attn_implementation=sdpa"
}

echo "=== Step 8: 其它常用依赖 ==="
pip install "ray[default]>=2.41.0,<=2.50.0" "transformers<=4.57.3" accelerate datasets hydra-core wandb pandas "pyarrow>=19.0.0" peft

echo "=== Step 9: 最终再确认一次 torch 仍是 ROCm ==="
pip install "torch==2.8.0" --index-url "$TORCH_ROCM_INDEX" --force-reinstall
abort_if_not_rocm_torch

echo ""
echo "请运行: bash scripts/verify_rocm_training_env.sh"
echo "环境名: conda activate $ENV_NAME"
