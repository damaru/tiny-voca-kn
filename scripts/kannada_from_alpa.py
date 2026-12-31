"""Build a step-0 training checkpoint, expanding a source checkpoint's vocabulary.

Sources may be the released Alpa inference checkpoint (47 symbols) or an earlier
Kannada checkpoint (47 or 50 symbols). Existing symbol rows are copied; new
Kannada symbols (e_short, o_short, L) are initialised from their nearest
existing rows. The output uses the journal format train.py --init-from expects.
"""

import argparse
import hashlib
import json
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch

from kannada.config import CHECKPOINT_FORMAT, Config
from kannada.text import SYMBOLS, frontend_fingerprint


def expanded_tokens(old_symbols, old_weight):
    rows = {symbol: old_weight[index] for index, symbol in enumerate(old_symbols)}
    merged = []
    for symbol in SYMBOLS:
        if symbol in rows:
            merged.append(rows[symbol].clone())
        elif symbol == "e_short":
            merged.append(rows["e"].clone())
        elif symbol == "o_short":
            merged.append(rows["o"].clone())
        elif symbol == "L":
            merged.append(0.7 * rows["l"] + 0.3 * rows["q"])
        else:
            raise ValueError(f"no starting row for new symbol {symbol!r}")
    return torch.stack(merged)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    config = Config()
    source = torch.load(args.source, map_location="cpu", weights_only=True)
    if source.get("format_version") != CHECKPOINT_FORMAT:
        raise ValueError("unsupported source checkpoint format")
    source_config = dict(source["config"])
    target_config = config.to_dict()
    source_speakers = list(source_config.get("speakers", []))
    target_speakers = list(target_config["speakers"])
    different = sorted(key for key in target_config
                       if key not in ("vocab_size", "speakers") and source_config.get(key) != target_config[key])
    if different or source_speakers != target_speakers or source_config.get("vocab_size", 0) > target_config["vocab_size"]:
        raise ValueError(f"source checkpoint configuration is incompatible: {different}")
    old_symbols = source["frontend"]["symbols"]
    weights = {name: tensor.clone() for name, tensor in source["model"].items()}
    if len(old_symbols) != source_config["vocab_size"] or weights["tokens.weight"].shape[0] != len(old_symbols):
        raise ValueError("source checkpoint symbol table does not match its config")
    weights["tokens.weight"] = expanded_tokens(old_symbols, weights["tokens.weight"])
    checkpoint = {
        "format_version": CHECKPOINT_FORMAT,
        "config": target_config,
        "frontend": frontend_fingerprint(),
        "annotation": f"from-{args.source.stem}",
        "step": 0,
        "datasets": [],
        "recipe": {"gan_start": 0},
        "system": {"model." + name: tensor for name, tensor in weights.items()},
        "origin": {
            "model": str(args.source),
            "sha256": hashlib.sha256(args.source.read_bytes()).hexdigest(),
            "symbols": len(old_symbols),
            "voices": list(config.speakers),
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix(args.output.suffix + ".tmp")
    torch.save(checkpoint, temporary)
    temporary.replace(args.output)
    print(json.dumps({"output": str(args.output), "tensors": len(checkpoint["system"]),
                      "symbols": [len(old_symbols), len(SYMBOLS)], **checkpoint["origin"]}))


if __name__ == "__main__":
    main()
