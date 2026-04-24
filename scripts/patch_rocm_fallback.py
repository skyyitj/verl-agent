#!/usr/bin/env python3
"""
Patch dp_actor.py and dp_critic.py to add pure PyTorch fallback
for flash_attn.bert_padding functions on ROCm environments.

Usage (run from verl-agent repo root):
    python3 scripts/patch_rocm_fallback.py
"""
import re
import sys
from pathlib import Path

FALLBACK_FUNCS = '''
def _unpad_input_fallback(hidden_states, attention_mask):
    """Pure PyTorch fallback for flash_attn.bert_padding.unpad_input."""
    seqlens_in_batch = attention_mask.sum(dim=-1, dtype=torch.int32)
    indices = torch.nonzero(attention_mask.flatten(), as_tuple=False).flatten()
    max_seqlen_in_batch = seqlens_in_batch.max().item()
    cu_seqlens = torch.nn.functional.pad(torch.cumsum(seqlens_in_batch, dim=0, dtype=torch.int32), (1, 0))
    output = hidden_states.reshape(-1, *hidden_states.shape[2:])[indices]
    return output, indices, cu_seqlens, max_seqlen_in_batch


def _index_first_axis_fallback(hidden_states, indices):
    """Pure PyTorch fallback for flash_attn.bert_padding.index_first_axis."""
    return hidden_states[indices]


def _pad_input_fallback(hidden_states, indices, batch_size, seqlen):
    """Pure PyTorch fallback for flash_attn.bert_padding.pad_input."""
    output = torch.zeros(batch_size * seqlen, *hidden_states.shape[1:], device=hidden_states.device, dtype=hidden_states.dtype)
    output[indices] = hidden_states
    return output.reshape(batch_size, seqlen, *hidden_states.shape[1:])


try:
    from einops import rearrange
except ImportError:
    rearrange = None

'''

def patch_file(filepath: Path):
    content = filepath.read_text()

    # Pattern 1: dp_actor.py original (with try/except that sets None)
    old_actor = """if is_cuda_available:
    try:
        from flash_attn.bert_padding import index_first_axis, pad_input, rearrange, unpad_input
    except ImportError:
        # ROCm environment: flash_attn compiled for different ROCm version, skip
        index_first_axis = pad_input = rearrange = unpad_input = None
elif is_npu_available:
    from transformers.integrations.npu_flash_attention import index_first_axis, pad_input, rearrange, unpad_input"""

    # Pattern 2: dp_critic.py original (no try/except)
    old_critic = """if is_cuda_available:
    from flash_attn.bert_padding import pad_input, unpad_input, rearrange, index_first_axis
elif is_npu_available:
    from transformers.integrations.npu_flash_attention import pad_input, unpad_input, rearrange, index_first_axis"""

    # Pattern 3: already patched but with narrow except
    old_patched_narrow_actor = """    try:
        from flash_attn.bert_padding import index_first_axis, pad_input, rearrange, unpad_input
    except (ImportError, RuntimeError):
        logging.warning("flash_attn.bert_padding not available, using pure PyTorch fallback for unpad/pad functions")
        unpad_input = _unpad_input_fallback
        pad_input = _pad_input_fallback
        index_first_axis = _index_first_axis_fallback"""

    old_patched_narrow_critic = """    try:
        from flash_attn.bert_padding import pad_input, unpad_input, rearrange, index_first_axis
    except (ImportError, RuntimeError):
        logging.warning("flash_attn.bert_padding not available, using pure PyTorch fallback for unpad/pad functions")
        unpad_input = _unpad_input_fallback
        pad_input = _pad_input_fallback
        index_first_axis = _index_first_axis_fallback"""

    new_import_block_actor = """if is_cuda_available:
    try:
        from flash_attn.bert_padding import index_first_axis, pad_input, rearrange, unpad_input
    except Exception:
        logging.warning("flash_attn.bert_padding not available, using pure PyTorch fallback for unpad/pad functions")
        unpad_input = _unpad_input_fallback
        pad_input = _pad_input_fallback
        index_first_axis = _index_first_axis_fallback
elif is_npu_available:
    from transformers.integrations.npu_flash_attention import index_first_axis, pad_input, rearrange, unpad_input"""

    new_import_block_critic = """if is_cuda_available:
    try:
        from flash_attn.bert_padding import pad_input, unpad_input, rearrange, index_first_axis
    except Exception:
        logging.warning("flash_attn.bert_padding not available, using pure PyTorch fallback for unpad/pad functions")
        unpad_input = _unpad_input_fallback
        pad_input = _pad_input_fallback
        index_first_axis = _index_first_axis_fallback
elif is_npu_available:
    from transformers.integrations.npu_flash_attention import pad_input, unpad_input, rearrange, index_first_axis"""

    changed = False
    fname = filepath.name

    # Check if fallback functions already exist
    has_fallback = "_unpad_input_fallback" in content

    if old_actor in content:
        if not has_fallback:
            content = content.replace(old_actor, FALLBACK_FUNCS + new_import_block_actor)
        else:
            content = content.replace(old_actor, new_import_block_actor)
        changed = True
    elif old_critic in content:
        if not has_fallback:
            content = content.replace(old_critic, FALLBACK_FUNCS + new_import_block_critic)
        else:
            content = content.replace(old_critic, new_import_block_critic)
        changed = True
    elif old_patched_narrow_actor in content:
        content = content.replace(
            "except (ImportError, RuntimeError):",
            "except Exception:"
        )
        changed = True
    elif old_patched_narrow_critic in content:
        content = content.replace(
            "except (ImportError, RuntimeError):",
            "except Exception:"
        )
        changed = True
    elif "except Exception:" in content and "_unpad_input_fallback" in content:
        print(f"  [SKIP] {filepath} - already fully patched")
        return

    if changed:
        filepath.write_text(content)
        print(f"  [OK]   {filepath} - patched successfully")
    else:
        print(f"  [WARN] {filepath} - no matching pattern found, may need manual edit")


def main():
    repo_root = Path(__file__).resolve().parent.parent
    targets = [
        repo_root / "verl" / "workers" / "actor" / "dp_actor.py",
        repo_root / "verl" / "workers" / "critic" / "dp_critic.py",
    ]

    print("Patching flash_attn fallback for ROCm compatibility...\n")
    for target in targets:
        if not target.exists():
            print(f"  [ERR]  {target} - file not found!")
            continue
        patch_file(target)

    print("\nDone! You can now run training with use_remove_padding=True on ROCm.")


if __name__ == "__main__":
    main()
