"""
Offline version of prepare.py - generates placeholder parquet files
without downloading anything from HuggingFace.

The original prepare.py downloads 'hiyouga/geometry3k' but only uses it
as a placeholder to indicate modality and data size. The actual agent input
comes from env.step(), not from this dataset.
"""

import os
import argparse
import pyarrow as pa
import pyarrow.parquet as pq


def create_parquet(split, data_size, mode, output_path):
    rows = []
    for idx in range(data_size):
        prompt_content = "<image>" if mode == "visual" else ""
        row = {
            "data_source": mode,
            "prompt": [{"role": "user", "content": prompt_content}],
            "ability": "agent",
            "extra_info": {"split": split, "index": idx},
        }
        rows.append(row)

    table = pa.table({
        "data_source": [r["data_source"] for r in rows],
        "prompt": [r["prompt"] for r in rows],
        "ability": [r["ability"] for r in rows],
        "extra_info": [r["extra_info"] for r in rows],
    })
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    pq.write_table(table, output_path)
    print(f"Saved {split} data ({data_size} rows) to {output_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", default="text", choices=["visual", "text"])
    parser.add_argument("--local_dir", default="~/data/verl-agent/")
    parser.add_argument("--train_data_size", default=256, type=int)
    parser.add_argument("--val_data_size", default=256, type=int)
    args = parser.parse_args()

    local_dir = os.path.expanduser(os.path.join(args.local_dir, args.mode))
    print(f"Processing data for mode: {args.mode} (offline)")

    create_parquet("train", args.train_data_size, args.mode,
                   os.path.join(local_dir, "train.parquet"))
    create_parquet("test", args.val_data_size, args.mode,
                   os.path.join(local_dir, "test.parquet"))
    print("Done!")
