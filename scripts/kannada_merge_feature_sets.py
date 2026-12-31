"""Merge feature directories without re-extracting acoustic features."""

import argparse
import json
import os
from pathlib import Path
import shutil


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", nargs="+", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    schema = None
    for source in args.inputs:
        candidate = source / "features.json"
        if candidate.exists() and schema is None:
            schema = json.loads(candidate.read_text())
    if schema is not None:
        (args.output / "features.json").write_text(json.dumps(schema))
    for split in ("train", "validation", "test"):
        out_dir = args.output / split
        out_dir.mkdir(exist_ok=True)
        entries, seen = [], set()
        for source in args.inputs:
            manifest = source / (split + ".jsonl")
            metadata = source / (split + ".preparation.json")
            if not manifest.exists():
                continue
            if not metadata.exists() or not json.loads(metadata.read_text()).get("complete"):
                raise ValueError(f"{source} split {split} is incomplete")
            for line in manifest.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                row = json.loads(line)
                if row["id"] in seen:
                    raise ValueError(f"duplicate id across feature sets: {row['id']}")
                seen.add(row["id"])
                src = source / row["path"]
                dst = args.output / row["path"]
                dst.parent.mkdir(exist_ok=True)
                if not dst.exists():
                    try:
                        os.link(src, dst)
                    except OSError:
                        shutil.copy2(src, dst)
                entries.append(row)
        (args.output / (split + ".jsonl")).write_text(
            "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in entries), encoding="utf-8")
        (args.output / (split + ".preparation.json")).write_text(json.dumps(
            {"identity": {"merged_sources": [str(p) for p in args.inputs]}, "complete": True,
             "accepted": len(entries), "rejected": 0}), encoding="utf-8")
        print(split, len(entries))


if __name__ == "__main__":
    main()
