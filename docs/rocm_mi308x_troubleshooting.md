# AMD MI308X（ROCm）环境下 verl-agent 训练问题排查记录

> **环境**：python 3.10.13 / torch 2.8+rocm7.0.2 / vllm 0.11.x rocm702 / Ray  
> **模型**：Qwen2.5-1.5B-Instruct  
> **任务**：GRPO + AlfWorld 环境 Agent 训练  
> **脚本**：`examples/grpo_trainer/run_308_vllm.sh`

---

## 问题 1：flash_attn 导入成功但函数为 None

### 现象

训练启动后，在 `dp_actor.py` 的 `_forward_micro_batch` 中调用 `unpad_input()` 时报错：

```
TypeError: 'NoneType' object is not callable
```

### 原因

ROCm 环境下 `flash_attn` 包可以被 `import`，但其 C 扩展（`_rocm_C*.so`）未正确编译或加载，导致 `flash_attn.bert_padding` 中的 `unpad_input`、`pad_input`、`index_first_axis` 等函数虽然能导入但值为 `None`。

### 解决方案

在 `verl/workers/actor/dp_actor.py` 和 `verl/workers/critic/dp_critic.py` 中添加纯 PyTorch fallback 实现，并在导入后检查函数是否为 `None`：

```python
def _unpad_input_fallback(hidden_states, attention_mask):
    seqlens_in_batch = attention_mask.sum(dim=-1, dtype=torch.int32)
    indices = torch.nonzero(attention_mask.flatten(), as_tuple=False).flatten()
    max_seqlen_in_batch = seqlens_in_batch.max().item()
    cu_seqlens = torch.nn.functional.pad(
        torch.cumsum(seqlens_in_batch, dim=0, dtype=torch.int32), (1, 0)
    )
    output = hidden_states.reshape(-1, *hidden_states.shape[2:])[indices]
    return output, indices, cu_seqlens, max_seqlen_in_batch

def _pad_input_fallback(hidden_states, indices, batch, seqlen):
    output = torch.zeros(batch * seqlen, *hidden_states.shape[1:],
                         device=hidden_states.device, dtype=hidden_states.dtype)
    output[indices] = hidden_states
    return output.reshape(batch, seqlen, *hidden_states.shape[1:])

def _index_first_axis_fallback(hidden_states, indices):
    return hidden_states[indices]

# 导入逻辑
unpad_input = _unpad_input_fallback
pad_input = _pad_input_fallback
index_first_axis = _index_first_axis_fallback

if is_cuda_available:
    try:
        from flash_attn.bert_padding import index_first_axis, pad_input, unpad_input
        if unpad_input is None:
            raise ImportError("flash_attn functions are None (ROCm C extension not functional)")
    except Exception:
        unpad_input = _unpad_input_fallback
        pad_input = _pad_input_fallback
        index_first_axis = _index_first_axis_fallback
```

### 涉及文件

- `verl/workers/actor/dp_actor.py`
- `verl/workers/critic/dp_critic.py`

---

## 问题 2：rearrange 同样为 None

### 现象

修复 `unpad_input` 后，训练在同一位置报新错误：

```
TypeError: 'NoneType' object is not callable
```

指向 `rearrange(position_ids, "c b s ... -> (b s) c ...")` 调用。

### 原因

`from flash_attn.bert_padding import ..., rearrange` 导入时，`rearrange`（实际是 `einops.rearrange` 的再导出）也为 `None`。第一次修复时 `except` 块只恢复了 `unpad_input`/`pad_input`/`index_first_axis`，遗漏了 `rearrange`。

### 解决方案

添加 `_rearrange_fallback`，覆盖代码中实际使用的两种 pattern：

```python
def _rearrange_fallback(tensor, pattern):
    if pattern == "c b s ... -> (b s) c ...":
        c, b, s = tensor.shape[:3]
        rest = tensor.shape[3:]
        return tensor.permute(1, 2, 0, *range(3, tensor.dim())).reshape(b * s, c, *rest)
    elif pattern == "b s ... -> (b s) ...":
        b, s = tensor.shape[:2]
        rest = tensor.shape[2:]
        return tensor.reshape(b * s, *rest)
    else:
        raise NotImplementedError(f"Unsupported pattern: {pattern}")
```

并在 `except` 块中同步恢复 `rearrange = _rearrange_fallback`。

### 涉及文件

- `verl/workers/actor/dp_actor.py`
- `verl/workers/critic/dp_critic.py`

---

## 问题 3：`_pad_input_fallback` 参数名不匹配

### 现象

```
TypeError: _pad_input_fallback() got an unexpected keyword argument 'batch'
```

### 原因

原生 `flash_attn.bert_padding.pad_input` 的签名使用参数名 `batch`，而 fallback 函数最初定义为 `batch_size`。调用方使用关键字参数 `pad_input(..., batch=..., seqlen=...)` 时参数名不匹配。

### 解决方案

将 fallback 函数的参数名从 `batch_size` 改为 `batch`，与原生 API 保持一致：

```python
def _pad_input_fallback(hidden_states, indices, batch, seqlen):
    ...
```

### 涉及文件

- `verl/workers/actor/dp_actor.py`
- `verl/workers/critic/dp_critic.py`

---

## 问题 4：Ray GCS Server 崩溃

### 现象

训练启动时 Ray GCS Server 在约 30 秒后崩溃：

```
[C] (gcs_server) ray_event_recorder.cc:41: Check failed: !exporting_started_
RayEventRecorder::StartExportingEvents() should be called only once.
```

随后主进程报错：

```
Failed to connect to GCS within 60 seconds. GCS may have been killed.
```

### 原因

Ray 的 Event Export API 在某些版本中存在 bug，`StartExportingEvents()` 被重复调用导致断言失败，GCS Server 进程 crash。

### 解决方案

在启动脚本中添加环境变量禁用相关功能：

```bash
export RAY_event_stats_print_interval_ms=0
export RAY_ENABLE_EXPORT_API_WRITE=0
```

同时建议添加：

```bash
export PYTHONDONTWRITEBYTECODE=1
export RAY_DASHBOARD_HOST=0.0.0.0
```

### 涉及文件

- `examples/grpo_trainer/run_308_vllm.sh`

---

## 问题 5：训练参数不合理

### 现象

训练能跑但效率不高或配置与实际行为不一致。

### 调整项

| 参数 | 修改前 | 修改后 | 原因 |
|------|--------|--------|------|
| `attn_implementation` | `flash_attention_2` | `eager` | 实际已 fallback 到纯 PyTorch，配置应与行为一致 |
| `ppo_mini_batch_size` | 32 | 16 | 应 ≤ `train_data_size`（16） |
| `tensor_model_parallel_size` | 2 | 1 | 1.5B 模型不需要 TP，减少通信开销 |
| `gpu_memory_utilization` | 0.6 | 0.4 | TP=1 后训练侧需要更多显存 |
| `enforce_eager` | False | True | ROCm 上 vLLM CUDA graph 不稳定 |

---

## 最终可用的环境变量配置

```bash
# AMD ROCm
unset ROCR_VISIBLE_DEVICES
export HIP_VISIBLE_DEVICES=0,1,2,3
export GPU_DEVICE_ORDINAL=0,1,2,3
export ROCM_PATH=${ROCM_PATH:-/opt/rocm}

# LD_LIBRARY_PATH
TORCH_LIB=$(python3 -c "import torch, os; print(os.path.join(os.path.dirname(torch.__file__), 'lib'))")
export LD_LIBRARY_PATH="${TORCH_LIB}:/opt/rocm/lib:${LD_LIBRARY_PATH:-}"
export LIBRARY_PATH="/opt/rocm/lib:${LIBRARY_PATH:-}"

# vLLM on ROCm
export VLLM_USE_ROCM=1
export VLLM_USE_TRITON_FLASH_ATTN=0
export VLLM_ATTENTION_BACKEND=FLASH_ATTN
export VLLM_USE_V1=1

# Network
export NCCL_SOCKET_IFNAME=eth0
export NCCL_IB_DISABLE=1
export NCCL_DEBUG=WARN
export HSA_FORCE_FINE_GRAIN_PCIE=1

# Ray 稳定性
export RAY_ACCEL_ENV_VAR_OVERRIDE_ON_ZERO=0
export RAY_event_stats_print_interval_ms=0
export RAY_ENABLE_EXPORT_API_WRITE=0
export PYTHONDONTWRITEBYTECODE=1
```

---

## 修改文件清单

| 文件 | 修改内容 |
|------|----------|
| `verl/workers/actor/dp_actor.py` | 添加 4 个 fallback 函数 + 健壮的导入逻辑 |
| `verl/workers/critic/dp_critic.py` | 同上 + 删除文件头部裸 import |
| `examples/grpo_trainer/run_308_vllm.sh` | Ray 环境变量 + 训练参数调优 |
