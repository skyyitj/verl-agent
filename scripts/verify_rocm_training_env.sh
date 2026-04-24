#!/bin/bash
set -euo pipefail

# 训练前环境验收（AMD ROCm）。在 verl-vllm 环境中执行：
#   conda activate verl-vllm
#   bash scripts/verify_rocm_training_env.sh

echo "=== 1) PyTorch 必须是 ROCm ==="
python - <<'PY'
import torch
print("torch:", torch.__version__)
print("hip:", torch.version.hip)
assert torch.version.hip is not None, "FAIL: 不是 ROCm 版 PyTorch（hip 为 None）。请重装 torch --index-url https://download.pytorch.org/whl/rocm6.3"
assert torch.cuda.is_available(), "FAIL: ROCm 下 torch.cuda.is_available() 应为 True"
print("GPU count:", torch.cuda.device_count())
PY

echo "=== 2) vLLM 必须是 ROCm 构建（磁盘上应有 _rocm_C*.so）==="
python - <<'PY'
import glob
import os
import sys

import vllm

base = os.path.dirname(vllm.__file__)
rocm = glob.glob(os.path.join(base, "_rocm_C*.so"))
print("vllm:", vllm.__version__, "| pkg:", base)
if not rocm:
    print(
        "FAIL: 未找到 _rocm_C*.so，说明这是 PyPI 上的 CUDA 版 vLLM。\n"
        "请卸载后安装平台提供的 ROCm wheel，或源码编译；不要只用 pip install vllm==..."
    )
    raise SystemExit(1)
print("found:", os.path.basename(rocm[0]))
PY

echo "=== 3) vLLM 原生扩展可加载 ==="
python - <<'PY'
import importlib
import vllm
print("vllm:", vllm.__version__)
try:
    importlib.import_module("vllm._C")
    print("vllm._C: OK")
except Exception as e:
    print("vllm._C: FAIL", e)
    raise SystemExit(1)
try:
    importlib.import_module("vllm._rocm_C")
    print("vllm._rocm_C: OK")
except Exception as e:
    print("vllm._rocm_C: FAIL", e)
    raise SystemExit(1)
PY

echo "=== 4) verl（本仓库）可导入 ==="
python - <<'PY'
try:
    import verl

    print("verl OK |", getattr(verl, "__file__", ""))
except ImportError as e:
    print("FAIL:", e)
    print(
        "请在 verl-agent 仓库根目录执行：pip install -e .\n"
        "示例：cd /path/to/verl-agent && pip install -e ."
    )
    raise SystemExit(1)
PY

echo ""
echo "全部通过。可以开始训练。"
echo "若仍失败，请检查：pip show torch | grep Version 是否含 rocm；pip show vllm 是否带 _rocm_C。"
