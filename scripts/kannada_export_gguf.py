"""Convert a Kannada inference checkpoint (.pt) to a GGUF v3 file.

The GGUF stores the 184 model tensors as F32 under `model/<name>` using the
same packed order/names as tiny-voca/Alpa, plus explicit Kannada metadata
(symbols, voices, phone/vowel ids, config and inference Polish settings).
"""

import argparse
import json
import struct
import sys
from dataclasses import asdict
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from kannada.config import Config
from kannada.model import Polish
from kannada.text import PHONES, SYMBOLS, SYMBOL_TO_ID, VOWELS

ALIGNMENT = 32
GGML_TYPE_F32 = 0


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


def packed_tensors(model):
    """Return [(name, tensor)] in the Blood/Craft/tiny-voca packed order."""
    result = []
    for i, name in enumerate(names_in_order()):
        key = "syllable_weight.weight" if name == "stress" else name + ".weight"
        if key not in model:
            raise KeyError(key)
        result.append((f"model/{name}.weight", model[key].detach().cpu().float().contiguous()))
        if i >= 4:
            bkey = name + ".bias"
            if bkey not in model:
                raise KeyError(bkey)
            result.append((f"model/{name}.bias", model[bkey].detach().cpu().float().contiguous()))
    return result


def gguf_string(out, s):
    b = s.encode("utf-8")
    out += struct.pack("<Q", len(b))
    return out + b


def gguf_value(out, kind, value):
    # GGUF metadata value types: 4=u32, 6=f32, 8=string, 9=array
    if kind == "u32":
        return out + struct.pack("<I", int(value))
    if kind == "f32":
        return out + struct.pack("<f", float(value))
    if kind == "str":
        return gguf_string(out, str(value))
    if kind == "str_arr":
        out += struct.pack("<IQ", 8, len(value))
        for item in value:
            out = gguf_string(out, str(item))
        return out
    if kind == "u32_arr":
        out += struct.pack("<IQ", 4, len(value))
        for item in value:
            out += struct.pack("<I", int(item))
        return out
    raise ValueError(kind)


def write_gguf(checkpoint_path, output_path, source_name=None):
    state = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    if "model" not in state:
        raise ValueError("expected an inference checkpoint with a 'model' state dict")
    config = Config.from_dict(state["config"])
    model = state["model"]
    if config.vocab_size != len(SYMBOLS):
        raise ValueError(f"expected {len(SYMBOLS)} symbols, checkpoint has {config.vocab_size}")
    tensors = packed_tensors(model)
    if len(tensors) != 184:
        raise ValueError(f"expected 184 tensors, got {len(tensors)}")

    symbols = list(SYMBOLS)
    phone_ids = sorted(SYMBOL_TO_ID[p] for p in PHONES)
    vowel_ids = sorted(SYMBOL_TO_ID[p] for p in VOWELS + ("e_short", "o_short"))
    source_name = source_name or Path(checkpoint_path).name
    step = int(state.get("step", 0))

    metadata = [
        ("general.architecture", "str", "tiny-voca-kn"),
        ("general.name", "str", "tiny-voca-kn"),
        ("general.file_type", "u32", 0),  # all F32
        ("general.license", "str", "apache-2.0"),
        ("general.alignment", "u32", ALIGNMENT),
        ("general.description", "str", "4.5M-parameter two-voice Kannada TTS adapted from tiny-voca/Alpa"),
        ("tinyvoca.format", "str", "tiny-voca-kn-gguf-v1"),
        ("tinyvoca.language", "str", "kn"),
        ("tinyvoca.step", "u32", step),
        ("tinyvoca.source_checkpoint", "str", source_name),
        ("tinyvoca.vocab_size", "u32", len(symbols)),
        ("tinyvoca.sample_rate", "u32", config.sample_rate),
        ("tinyvoca.hop", "u32", config.hop),
        ("tinyvoca.max_tokens", "u32", config.max_tokens),
        ("tinyvoca.max_frames", "u32", config.max_frames),
        ("tinyvoca.pitch_reference_hz", "f32", config.pitch_reference_hz),
        ("tinyvoca.f0_min", "f32", config.f0_min),
        ("tinyvoca.f0_max", "f32", config.f0_max),
        ("tinyvoca.harmonic_limit", "f32", config.harmonic_limit),
        ("tinyvoca.voices", "str_arr", list(config.speakers)),
        ("tokenizer.ggml.model", "str", "tiny-voca-kn"),
        ("tokenizer.ggml.tokens", "str_arr", symbols),
        ("tokenizer.ggml.padding_token_id", "u32", SYMBOL_TO_ID["<pad>"]),
        ("tokenizer.ggml.bos_token_id", "u32", SYMBOL_TO_ID["<bos>"]),
        ("tokenizer.ggml.eos_token_id", "u32", SYMBOL_TO_ID["<eos>"]),
        ("tokenizer.ggml.unknown_token_id", "u32", SYMBOL_TO_ID["<unk>"]),
        ("tinyvoca.phone_ids", "u32_arr", phone_ids),
        ("tinyvoca.vowel_ids", "u32_arr", vowel_ids),
        ("tinyvoca.polish", "str", json.dumps(asdict(Polish()), separators=(",", ":"))),
        ("tinyvoca.hiss_clean_tokens", "str_arr", ["s"]),
        ("tinyvoca.config", "str", json.dumps(config.to_dict(), separators=(",", ":"))),
    ]

    # Header, metadata, tensor directory
    out = bytearray()
    out += b"GGUF"
    out += struct.pack("<IQQ", 3, len(tensors), len(metadata))
    for key, kind, value in metadata:
        out = gguf_string(bytes(out), key)
        type_tag = {"u32": 4, "f32": 6, "str": 8, "str_arr": 9, "u32_arr": 9}[kind]
        out += struct.pack("<I", type_tag)
        out = bytearray(gguf_value(out, kind, value))

    # Tensor infos and aligned data offsets
    offsets = []
    cursor = 0
    blobs = []
    for name, tensor in tensors:
        raw = tensor.numpy().astype("<f4", copy=False).tobytes()
        offsets.append(cursor)
        blobs.append(raw)
        cursor += len(raw)
        cursor = (cursor + ALIGNMENT - 1) // ALIGNMENT * ALIGNMENT

    for (name, tensor), offset in zip(tensors, offsets):
        out = gguf_string(bytes(out), name)
        dims = list(reversed(tuple(tensor.shape)))
        out += struct.pack("<I", len(dims))
        for d in dims:
            out += struct.pack("<Q", d)
        out += struct.pack("<IQ", GGML_TYPE_F32, offset)
        out = bytearray(out)

    # data section aligned from start of file
    header_end = len(out)
    data_start = (header_end + ALIGNMENT - 1) // ALIGNMENT * ALIGNMENT
    out += b"\x00" * (data_start - header_end)
    for raw, offset in zip(blobs, offsets):
        target = data_start + offset
        if len(out) < target:
            out += b"\x00" * (target - len(out))
        out += raw
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_bytes(out)
    return {
        "output": str(output_path),
        "bytes": len(out),
        "tensors": len(tensors),
        "metadata": len(metadata),
        "step": step,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--source-name", default=None)
    args = parser.parse_args()
    print(json.dumps(write_gguf(args.checkpoint, args.output, args.source_name)))


if __name__ == "__main__":
    main()
