"""Export a Kannada inference checkpoint to a simple Craft-readable weight file.

Format:
  magic  b"TVKN"
  u32le  header length
  UTF-8 JSON header with symbols/voices/config/polish/tensor order
  float32le tensors, concatenated in header["tensors"] order (C order)

Tensor order matches Blood's tiny-voca packed order so the same synthesis
backend can be reused: tokens, stress, voices, frame_voices, then for each
remaining name weight+bias.  Kannada's syllable_weight.weight is exported as
"stress.weight" (same 3x192 shape, values 0/1/2).
"""
import argparse
import json
import struct
from dataclasses import asdict
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import torch

from kannada.text import SYMBOLS, PHONES, VOWELS, SYMBOL_TO_ID
from kannada.config import Config
from kannada.model import Polish


def names_in_order():
    names = ["tokens", "stress", "voices", "frame_voices"]
    for prefix, count in (("encoder", 4), ("prosody_stack", 2), ("acoustic_stack", 5)):
        parts = ["norm1", "attention.qkv", "attention.out", "norm2", "depthwise", "expand", "project"]
        for i in range(count):
            for part in parts:
                names.append(f"{prefix}.blocks.{i}.{part}")
        names.append(f"{prefix}.norm")
        if prefix == "encoder":
            names += ["duration.conv1", "duration.norm1", "duration.conv2", "duration.norm2", "duration.out", "frame_position"]
        elif prefix == "prosody_stack":
            names += ["prosody_head", "prosody_projection"]
        elif prefix == "acoustic_stack":
            names += ["vocoder.harmonic", "vocoder.noise"]
    return names


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    args = ap.parse_args()
    state = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    model = state["model"]
    config = Config.from_dict(state["config"])
    names = names_in_order()
    tensors = []
    order = []
    for i, name in enumerate(names):
        key = "syllable_weight.weight" if name == "stress" else name + ".weight"
        if key not in model:
            raise KeyError(key)
        tensors.append(model[key].detach().cpu().to(torch.float32).contiguous())
        order.append(key)
        if i >= 4:
            bkey = name + ".bias"
            if bkey not in model:
                raise KeyError(bkey)
            tensors.append(model[bkey].detach().cpu().to(torch.float32).contiguous())
            order.append(bkey)
    header = {
        "format": "tiny-voca-kn-v1",
        "vocab_size": len(SYMBOLS),
        "symbols": list(SYMBOLS),
        "phone_ids": sorted(SYMBOL_TO_ID[p] for p in PHONES),
        "vowel_ids": sorted(SYMBOL_TO_ID[p] for p in VOWELS + ("e_short", "o_short")),
        "voices": list(config.speakers),
        "sample_rate": config.sample_rate,
        "hop": config.hop,
        "max_tokens": config.max_tokens,
        "max_frames": config.max_frames,
        "pitch_reference_hz": config.pitch_reference_hz,
        "f0_min": config.f0_min,
        "f0_max": config.f0_max,
        "harmonic_limit": config.harmonic_limit,
        "polish": asdict(Polish()),
        "tensors": order,
        "shapes": [list(t.shape) for t in tensors],
    }
    raw = json.dumps(header, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("wb") as f:
        f.write(b"TVKN")
        f.write(struct.pack("<I", len(raw)))
        f.write(raw)
        for t in tensors:
            f.write(t.numpy().tobytes())
    mb = args.output.stat().st_size / 1e6
    print(json.dumps({"output": str(args.output), "tensors": len(tensors), "bytes": args.output.stat().st_size, "mb": round(mb, 2)}))


if __name__ == "__main__":
    main()
