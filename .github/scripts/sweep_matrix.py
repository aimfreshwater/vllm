#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Generate a GitHub Actions matrix from a vllm bench sweep config JSON.

Usage:
    python sweep_matrix.py <config.json> [--param-type serve|bench]

The script reads the sweep parameter JSON (list or dict format) and emits
a JSON array suitable for ``fromJson()`` in a GitHub Actions matrix.

Each element looks like:
    {"name": "<benchmark_name>", "index": 0, "params": "{...json...}"}

``name``  is shown in the GitHub Actions UI so you can immediately see
which config succeeded or failed.
"""
import argparse
import json
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", help="Path to sweep parameter JSON file")
    parser.add_argument(
        "--param-type",
        choices=["serve", "bench"],
        default="serve",
        help="Label prefix for unnamed configs (default: serve)",
    )
    args = parser.parse_args()

    with open(args.config) as f:
        data = json.load(f)

    # Normalise to list-of-dicts
    if isinstance(data, dict):
        records = [
            {"_benchmark_name": name, **params} for name, params in data.items()
        ]
    elif isinstance(data, list):
        records = data
    else:
        print(f"Unexpected top-level type: {type(data)}", file=sys.stderr)
        sys.exit(1)

    matrix = []
    for idx, record in enumerate(records):
        name = record.get("_benchmark_name", f"{args.param_type}-{idx}")
        matrix.append(
            {
                "name": str(name),
                "index": idx,
                "params": json.dumps(record),
            }
        )

    print(json.dumps(matrix))


if __name__ == "__main__":
    main()
