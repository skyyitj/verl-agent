"""
Test which attention backends work on MI308X ROCm and benchmark speed.

Usage:
    export HIP_VISIBLE_DEVICES=0
    python test_attn_speed.py
"""

import time
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_PATH = (
    "/home/yitianjiao.ytj/.cache/huggingface/hub/"
    "models--Qwen--Qwen2.5-1.5B-Instruct/snapshots/"
    "989aa7980e4cf806f80c7fef2b1adb7bc71aa306"
)

PROMPT = "Write a 200-word essay about artificial intelligence."
NUM_TOKENS = 256
WARMUP = 1
REPEATS = 3


def benchmark(attn_impl: str):
    print(f"\n{'='*60}")
    print(f"Testing attn_implementation='{attn_impl}'")
    print(f"{'='*60}")

    try:
        model = AutoModelForCausalLM.from_pretrained(
            MODEL_PATH,
            torch_dtype=torch.bfloat16,
            device_map="cuda",
            trust_remote_code=True,
            attn_implementation=attn_impl,
        )
    except Exception as e:
        print(f"  FAILED to load: {e}")
        return None

    tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH, trust_remote_code=True)
    inputs = tokenizer(PROMPT, return_tensors="pt").to("cuda")
    model.eval()

    # Warmup
    for _ in range(WARMUP):
        with torch.no_grad():
            model.generate(**inputs, max_new_tokens=32, do_sample=False)

    torch.cuda.synchronize()

    # Benchmark
    times = []
    for i in range(REPEATS):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        with torch.no_grad():
            out = model.generate(**inputs, max_new_tokens=NUM_TOKENS, do_sample=False)
        torch.cuda.synchronize()
        t1 = time.perf_counter()
        times.append(t1 - t0)

    avg = sum(times) / len(times)
    tokens_per_sec = NUM_TOKENS / avg
    resp = tokenizer.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)

    print(f"  Avg time: {avg:.2f}s for {NUM_TOKENS} tokens")
    print(f"  Speed: {tokens_per_sec:.1f} tokens/sec")
    print(f"  Output (first 100 chars): {resp[:100]}")

    del model
    torch.cuda.empty_cache()
    return tokens_per_sec


def main():
    print(f"PyTorch: {torch.__version__}")
    print(f"GPU: {torch.cuda.get_device_name(0)}")

    # Check if flash_attn package is available
    try:
        import flash_attn
        print(f"flash_attn package: v{flash_attn.__version__}")
    except ImportError:
        print("flash_attn package: NOT installed")

    # Check PyTorch SDPA backends
    print(f"\nPyTorch SDPA backends available:")
    print(f"  flash_sdp:   {torch.backends.cuda.flash_sdp_enabled()}")
    print(f"  mem_eff_sdp: {torch.backends.cuda.mem_efficient_sdp_enabled()}")
    print(f"  math_sdp:    {torch.backends.cuda.math_sdp_enabled()}")

    results = {}
    for impl in ["eager", "sdpa", "flash_attention_2"]:
        speed = benchmark(impl)
        if speed:
            results[impl] = speed

    print(f"\n{'='*60}")
    print("SUMMARY")
    print(f"{'='*60}")
    for impl, speed in sorted(results.items(), key=lambda x: -x[1]):
        bar = "█" * int(speed / 2)
        print(f"  {impl:20s}: {speed:6.1f} tok/s  {bar}")

    if results:
        best = max(results, key=results.get)
        print(f"\n  Fastest: {best} ({results[best]:.1f} tok/s)")
        if "eager" in results and best != "eager":
            speedup = results[best] / results["eager"]
            print(f"  Speedup vs eager: {speedup:.1f}x")
        print(f"\n  To use in run_308.sh, add:")
        print(f"    actor_rollout_ref.model.override_config.attn_implementation={best}")
        if best != "eager":
            print(f"    actor_rollout_ref.rollout.enforce_eager=False")


if __name__ == "__main__":
    main()
