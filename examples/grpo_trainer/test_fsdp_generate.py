"""
Precise reproduction of verl's HF rollout generation under FSDP.

Tests multiple hypotheses:
  A) FSDP-wrapped module.generate()
  B) FSDP summon_full_params + _fsdp_wrapped_module.generate()
  C) Removing explicit position_ids from generate()
  D) Without torch.autocast (raw float32)

Run:
  export HIP_VISIBLE_DEVICES=0
  export TRANSFORMERS_NO_FLASH_ATTN=1
  export DISABLE_FLASH_ATTN=1
  torchrun --nproc_per_node=1 examples/grpo_trainer/test_fsdp_generate.py
"""

import os
import contextlib
import torch
import torch.distributed as dist
from torch.distributed.fsdp import FullyShardedDataParallel as FSDP, MixedPrecision
from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig

MODEL_PATH = (
    "/home/yitianjiao.ytj/.cache/huggingface/hub/"
    "models--Qwen--Qwen2.5-1.5B-Instruct/snapshots/"
    "989aa7980e4cf806f80c7fef2b1adb7bc71aa306"
)

PROMPT_MSGS = [
    {"role": "system", "content": "You are Qwen, created by Alibaba Cloud. You are a helpful assistant."},
    {"role": "user", "content": (
        "You are an expert agent operating in the ALFRED Embodied Environment.\n"
        "Your current observation is: -= Welcome to TextWorld, ALFRED! =-\n\n"
        "You are in the middle of a room. Looking quickly around you, you see "
        "a countertop 1, a fridge 1, a microwave 1, and a sinkbasin 1.\n\n"
        "Your task is to: put a hot egg in fridge.\n"
        "Your admissible actions of the current situation are: "
        "['go to countertop 1', 'go to fridge 1', 'go to microwave 1', "
        "'go to sinkbasin 1', 'inventory', 'look'].\n\n"
        "Now it's your turn to take an action.\n"
        "You should first reason step-by-step about the current situation. "
        "This reasoning process MUST be enclosed within <think> </think> tags.\n"
        "Once you've finished your reasoning, you should choose an admissible "
        "action for current step and present it within <action> </action> tags."
    )},
]


def compute_position_id_with_mask(mask):
    """Same as verl.utils.model.compute_position_id_with_mask"""
    return torch.clip(torch.cumsum(mask, dim=-1) - 1, min=0, max=None)


def is_garbage(text):
    return any(tok * 8 in text for tok in ["1", "2", "the", ",", " ", "to"])


def run_generate(label, module, input_ids, attention_mask, position_ids,
                 gen_config, eos_id, pad_id, use_autocast, use_position_ids,
                 param_ctx=None):
    ctx = param_ctx or contextlib.nullcontext()
    ac = torch.autocast(device_type="cuda", dtype=torch.bfloat16) if use_autocast else contextlib.nullcontext()

    extra = {"position_ids": position_ids} if use_position_ids else {}

    with ctx, ac, torch.no_grad():
        out = module.generate(
            input_ids=input_ids,
            attention_mask=attention_mask,
            **extra,
            do_sample=True,
            max_new_tokens=256,
            eos_token_id=eos_id,
            pad_token_id=pad_id,
            generation_config=gen_config,
            output_scores=False,
            return_dict_in_generate=True,
            use_cache=True,
        )
    return out.sequences


def main():
    # init distributed (required for FSDP)
    if not dist.is_initialized():
        dist.init_process_group(backend="nccl")
    rank = dist.get_rank()
    torch.cuda.set_device(rank)

    tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH, trust_remote_code=True)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    # Load model exactly as verl does: float32 for actor
    print(f"\n[Setup] Loading model in float32 (as verl actor)...")
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_PATH, torch_dtype=torch.float32, trust_remote_code=True
    ).cuda()
    model.eval()

    # Prepare input
    text = tokenizer.apply_chat_template(PROMPT_MSGS, tokenize=False, add_generation_prompt=True)
    inputs = tokenizer(text, return_tensors="pt", padding=True).to("cuda")
    input_ids = inputs["input_ids"]
    attention_mask = inputs["attention_mask"]
    position_ids = compute_position_id_with_mask(attention_mask)

    eos_id = tokenizer.eos_token_id
    pad_id = tokenizer.pad_token_id
    gen_config = GenerationConfig(do_sample=True, temperature=0.4, num_beams=1, top_p=1.0)

    # ========== Test A: Raw model (no FSDP), with position_ids ==========
    print("\n[Test A] Raw model + position_ids + autocast(bf16)...")
    seq = run_generate("A", model, input_ids, attention_mask, position_ids,
                       gen_config, eos_id, pad_id, use_autocast=True, use_position_ids=True)
    resp = tokenizer.decode(seq[0][input_ids.shape[1]:], skip_special_tokens=True)
    print(f"  {resp[:400]}")
    print(f"  {'*** GARBAGE ***' if is_garbage(resp) else 'OK'}")

    # ========== Test B: Raw model (no FSDP), WITHOUT position_ids ==========
    print("\n[Test B] Raw model + NO position_ids + autocast(bf16)...")
    seq = run_generate("B", model, input_ids, attention_mask, position_ids,
                       gen_config, eos_id, pad_id, use_autocast=True, use_position_ids=False)
    resp = tokenizer.decode(seq[0][input_ids.shape[1]:], skip_special_tokens=True)
    print(f"  {resp[:400]}")
    print(f"  {'*** GARBAGE ***' if is_garbage(resp) else 'OK'}")

    # ========== Now wrap in FSDP (same as verl) ==========
    print("\n[Setup] Wrapping model in FSDP (auto_wrap_policy=None, as verl HF rollout)...")
    mp = MixedPrecision(
        param_dtype=torch.bfloat16,
        reduce_dtype=torch.float32,
        buffer_dtype=torch.float32,
    )
    fsdp_model = FSDP(model, auto_wrap_policy=None, mixed_precision=mp)
    fsdp_model.eval()

    # ========== Test C: FSDP module.generate() (original verl code) ==========
    print("\n[Test C] FSDP module.generate() + position_ids + autocast(bf16)...")
    try:
        seq = run_generate("C", fsdp_model, input_ids, attention_mask, position_ids,
                           gen_config, eos_id, pad_id, use_autocast=True, use_position_ids=True)
        resp = tokenizer.decode(seq[0][input_ids.shape[1]:], skip_special_tokens=True)
        print(f"  {resp[:400]}")
        print(f"  {'*** GARBAGE ***' if is_garbage(resp) else 'OK'}")
    except Exception as e:
        print(f"  ERROR: {e}")

    # ========== Test D: FSDP summon + unwrapped module (our fix) ==========
    print("\n[Test D] FSDP summon_full_params + unwrapped._generate + position_ids + autocast(bf16)...")
    try:
        param_ctx = FSDP.summon_full_params(fsdp_model, writeback=False, recurse=True)
        seq = run_generate("D", fsdp_model._fsdp_wrapped_module, input_ids, attention_mask, position_ids,
                           gen_config, eos_id, pad_id, use_autocast=True, use_position_ids=True,
                           param_ctx=param_ctx)
        resp = tokenizer.decode(seq[0][input_ids.shape[1]:], skip_special_tokens=True)
        print(f"  {resp[:400]}")
        print(f"  {'*** GARBAGE ***' if is_garbage(resp) else 'OK'}")
    except Exception as e:
        print(f"  ERROR: {e}")

    # ========== Test E: FSDP summon + unwrapped, NO position_ids ==========
    print("\n[Test E] FSDP summon + unwrapped + NO position_ids + autocast(bf16)...")
    try:
        param_ctx = FSDP.summon_full_params(fsdp_model, writeback=False, recurse=True)
        seq = run_generate("E", fsdp_model._fsdp_wrapped_module, input_ids, attention_mask, position_ids,
                           gen_config, eos_id, pad_id, use_autocast=True, use_position_ids=False,
                           param_ctx=param_ctx)
        resp = tokenizer.decode(seq[0][input_ids.shape[1]:], skip_special_tokens=True)
        print(f"  {resp[:400]}")
        print(f"  {'*** GARBAGE ***' if is_garbage(resp) else 'OK'}")
    except Exception as e:
        print(f"  ERROR: {e}")

    # ========== Test F: FSDP summon + unwrapped, NO autocast (raw float32) ==========
    print("\n[Test F] FSDP summon + unwrapped + position_ids + NO autocast (fp32)...")
    try:
        param_ctx = FSDP.summon_full_params(fsdp_model, writeback=False, recurse=True)
        seq = run_generate("F", fsdp_model._fsdp_wrapped_module, input_ids, attention_mask, position_ids,
                           gen_config, eos_id, pad_id, use_autocast=False, use_position_ids=True,
                           param_ctx=param_ctx)
        resp = tokenizer.decode(seq[0][input_ids.shape[1]:], skip_special_tokens=True)
        print(f"  {resp[:400]}")
        print(f"  {'*** GARBAGE ***' if is_garbage(resp) else 'OK'}")
    except Exception as e:
        print(f"  ERROR: {e}")

    # ========== Test G: FSDP summon + unwrapped, NO position_ids, NO autocast ==========
    print("\n[Test G] FSDP summon + unwrapped + NO position_ids + NO autocast (fp32)...")
    try:
        param_ctx = FSDP.summon_full_params(fsdp_model, writeback=False, recurse=True)
        seq = run_generate("G", fsdp_model._fsdp_wrapped_module, input_ids, attention_mask, position_ids,
                           gen_config, eos_id, pad_id, use_autocast=False, use_position_ids=False,
                           param_ctx=param_ctx)
        resp = tokenizer.decode(seq[0][input_ids.shape[1]:], skip_special_tokens=True)
        print(f"  {resp[:400]}")
        print(f"  {'*** GARBAGE ***' if is_garbage(resp) else 'OK'}")
    except Exception as e:
        print(f"  ERROR: {e}")

    print("\n" + "=" * 60)
    print("DIAGNOSIS:")
    print("  If A garbage, B OK     → position_ids computation is wrong")
    print("  If A OK, C garbage     → FSDP.generate() is broken (ROCm)")
    print("  If C garbage, D OK     → unwrap fix works")
    print("  If D garbage, E OK     → position_ids + FSDP interaction bug")
    print("  If D garbage, F OK     → autocast(bf16) + FSDP interaction bug")
    print("  If all D-G garbage     → FSDP summon_full_params broken on ROCm")

    dist.destroy_process_group()


if __name__ == "__main__":
    main()
