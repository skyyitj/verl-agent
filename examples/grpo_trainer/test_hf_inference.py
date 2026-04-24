"""
Quick sanity check: can the HF engine generate coherent text on MI308X / ROCm?

Usage:
    python test_hf_inference.py [--model_path PATH]

Run with the same ROCm env vars as run_308.sh:
    export HIP_VISIBLE_DEVICES=0
    export TRANSFORMERS_NO_FLASH_ATTN=1
    export DISABLE_FLASH_ATTN=1
    python test_hf_inference.py
"""

import argparse
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

DEFAULT_MODEL = (
    "/home/yitianjiao.ytj/.cache/huggingface/hub/"
    "models--Qwen--Qwen2.5-1.5B-Instruct/snapshots/"
    "989aa7980e4cf806f80c7fef2b1adb7bc71aa306"
)

PROMPTS = [
    # 1) 简单问答
    [
        {"role": "system", "content": "You are a helpful assistant."},
        {"role": "user", "content": "What is 2 + 3? Answer in one sentence."},
    ],
    # 2) ALFWorld 风格的 prompt（与训练一致）
    [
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
    ],
]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_path", default=DEFAULT_MODEL)
    parser.add_argument("--max_new_tokens", type=int, default=256)
    args = parser.parse_args()

    print(f"PyTorch version : {torch.__version__}")
    print(f"CUDA available  : {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"Device count    : {torch.cuda.device_count()}")
        for i in range(torch.cuda.device_count()):
            print(f"  GPU {i}: {torch.cuda.get_device_name(i)}")
    print(f"Model path      : {args.model_path}")
    print("=" * 60)

    # ---------- quick matmul sanity check ----------
    print("\n[Test 0] Basic GPU matmul sanity check...")
    a = torch.randn(32, 32, device="cuda", dtype=torch.float16)
    b = torch.randn(32, 32, device="cuda", dtype=torch.float16)
    c = a @ b
    has_nan = torch.isnan(c).any().item()
    has_inf = torch.isinf(c).any().item()
    print(f"  matmul result has NaN: {has_nan}, Inf: {has_inf}")
    if has_nan or has_inf:
        print("  *** GPU arithmetic is broken — stop here and fix ROCm env ***")
        return

    # ---------- load model ----------
    print("\nLoading tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(args.model_path, trust_remote_code=True)

    print("Loading model (float16)...")
    model = AutoModelForCausalLM.from_pretrained(
        args.model_path,
        torch_dtype=torch.float16,
        device_map="auto",
        trust_remote_code=True,
    )
    model.eval()
    print("Model loaded.\n")

    # ---------- generate ----------
    for idx, messages in enumerate(PROMPTS, 1):
        print(f"[Test {idx}] {messages[-1]['content'][:80]}...")
        text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = tokenizer(text, return_tensors="pt").to(model.device)

        with torch.no_grad():
            # greedy (temperature=0) — 排除采样随机性
            out_greedy = model.generate(
                **inputs,
                max_new_tokens=args.max_new_tokens,
                do_sample=False,
            )
            # sampling (temperature=0.4) — 与训练一致
            out_sample = model.generate(
                **inputs,
                max_new_tokens=args.max_new_tokens,
                do_sample=True,
                temperature=0.4,
            )

        resp_greedy = tokenizer.decode(out_greedy[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)
        resp_sample = tokenizer.decode(out_sample[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)

        print(f"\n  [Greedy] {resp_greedy[:500]}")
        print(f"\n  [Sample T=0.4] {resp_sample[:500]}")

        # basic coherence check
        is_repetitive = any(
            tok * 10 in resp_greedy
            for tok in ["1", "2", "the", ",", " "]
        )
        if is_repetitive:
            print("\n  *** WARNING: greedy output looks repetitive / degenerate ***")
        print("\n" + "=" * 60)

    # ---------- bfloat16 test ----------
    # verl's HF rollout wraps generation with torch.autocast(dtype=torch.bfloat16).
    # Test whether bfloat16 is numerically stable on MI308X ROCm.
    print("\n[Test 3] bfloat16 matmul sanity check (verl uses bfloat16 autocast)...")
    with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
        a_bf = torch.randn(512, 512, device="cuda")
        b_bf = torch.randn(512, 512, device="cuda")
        c_bf = a_bf @ b_bf
    has_nan = torch.isnan(c_bf).any().item()
    has_inf = torch.isinf(c_bf).any().item()
    print(f"  bfloat16 matmul: NaN={has_nan}, Inf={has_inf}")

    print("\n[Test 4] bfloat16 model generation (matches verl HF rollout exactly)...")
    alfworld_msgs = PROMPTS[1]
    text = tokenizer.apply_chat_template(alfworld_msgs, tokenize=False, add_generation_prompt=True)
    inputs = tokenizer(text, return_tensors="pt").to(model.device)

    with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.bfloat16):
        out_bf16 = model.generate(
            **inputs,
            max_new_tokens=args.max_new_tokens,
            do_sample=True,
            temperature=0.4,
        )
    resp_bf16 = tokenizer.decode(out_bf16[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)
    print(f"\n  [bfloat16 Sample T=0.4] {resp_bf16[:500]}")
    is_bad = any(tok * 8 in resp_bf16 for tok in ["1", "2", "the", ",", " "])
    if is_bad:
        print("\n  *** CONFIRMED: bfloat16 autocast causes degenerate generation on MI308X! ***")
        print("  Fix: add 'actor_rollout_ref.model.fsdp_config.model_dtype=fp16' to run_308.sh")
        print("  or:  modify hf_rollout.py to use float16 autocast instead of bfloat16")
    else:
        print("\n  bfloat16 generation is fine.")
    print("\n" + "=" * 60)

    # ---------- batched + bfloat16 combined test (exact verl conditions) ----------
    print("\n[Test 5] Batched + bfloat16 autocast (exact verl HF rollout conditions)...")

    # Use the ALFWorld prompt with different lengths to force padding
    alfworld_msgs = PROMPTS[1]
    short_msgs = [
        {"role": "system", "content": "You are a helpful assistant."},
        {"role": "user", "content": "Say hello."},
    ]

    texts = [
        tokenizer.apply_chat_template(short_msgs, tokenize=False, add_generation_prompt=True),
        tokenizer.apply_chat_template(alfworld_msgs, tokenize=False, add_generation_prompt=True),
    ]

    # verl uses left-padding for decoder-only models during batched rollout
    tokenizer.padding_side = "left"
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    batch_inputs = tokenizer(texts, return_tensors="pt", padding=True).to(model.device)

    print(f"  Batch shape: {batch_inputs['input_ids'].shape}  "
          f"(pad ratio: {(batch_inputs['input_ids'] == tokenizer.pad_token_id).float().mean():.2%})")

    with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.bfloat16):
        batch_out = model.generate(
            **batch_inputs,
            max_new_tokens=args.max_new_tokens,
            do_sample=True,
            temperature=0.4,
        )

    for i, out in enumerate(batch_out):
        prompt_len = batch_inputs["input_ids"].shape[1]
        resp = tokenizer.decode(out[prompt_len:], skip_special_tokens=True)
        print(f"\n  [Batch item {i}] {resp[:400]}")
        is_bad = any(tok * 8 in resp for tok in ["1", "2", "the", ",", " "])
        if is_bad:
            print(f"  *** CONFIRMED: batch item {i} degenerate under bfloat16 autocast! ***")

    print("\n" + "=" * 60)
    print("\nDone. Diagnosis guide:")
    print("  Test 4 garbage (bfloat16 single)  → bfloat16 precision bug on MI308X")
    print("  Test 5 garbage (bfloat16 batched) → bfloat16 + padding bug on MI308X")
    print("  All OK                            → issue is in verl rollout config (group_size etc.)")
    print()
    print("If Test 4 or 5 shows garbage, fix by adding to run_308.sh:")
    print("  actor_rollout_ref.model.fsdp_config.model_dtype=fp16")
    print("  (also modify hf_rollout.py line 109: change bfloat16 → float16 in autocast)")


if __name__ == "__main__":
    main()
