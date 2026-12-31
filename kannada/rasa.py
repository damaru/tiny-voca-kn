"""Import the Sanskrit part of AI4Bharat's Rasa corpus into the layout ``alpa.prepare`` reads.

Rasa stores 48 kHz recordings inside Parquet shards, with the columns
``filename``, ``text``, ``gender``, ``style`` and ``audio``. This step keeps the
rows the project trains on, converts each recording to the model's sample rate
and writes, per split:

    <output>/<split>.jsonl      id, split, voice_id, text, audio and source fields
    <output>/audio/<id>.flac    mono, peak-normalised
    <output>/rasa.json          what was kept and what was left out, and why

* Styles: only those asked for (the neutral ones unless told otherwise).
* Text: a row is left out when the front end reports letters outside Sanskrit.
* Length: a row is left out when it is too short or exceeds the model's limits.
* Splits: Rasa's own train/test division repeats sentences across the two, so
  it is not used. The split is decided by the phoneme sequence, which puts
  every reading of a sentence, by either voice, in the same split.

Running it again continues: recordings already converted are not decoded again.
"""

import argparse
from collections import Counter
import hashlib
import io
import json
import math
import os
from pathlib import Path
import numpy as np
import soundfile as sf

from .config import Config
from .journal import atomic_json
from .text import phonemize

NEUTRAL_STYLES = ("WIKI", "CONV", "NEWS", "BOOK")
SPLITS = ("train", "validation", "test")
SOURCE_URL = "https://huggingface.co/datasets/ai4bharat/Rasa"
SOURCE_LICENSE = "CC-BY-4.0"
PEAK = 0.95


def split_of(symbols, validation_permille, test_permille):
    """Split of an utterance, from its phoneme tokens alone."""
    bucket = int(hashlib.sha256(" ".join(symbols).encode()).hexdigest()[:8], 16) % 1000
    if bucket < validation_permille:
        return "validation"
    return "test" if bucket < validation_permille + test_permille else "train"


def convert(recording, sample_rate):
    """Encoded recording -> mono float32 waveform at ``sample_rate``, peak-normalised."""
    from scipy.signal import resample_poly
    wave, rate = sf.read(io.BytesIO(recording), dtype="float64", always_2d=True)
    if wave.shape[1] != 1:
        raise ValueError("not a mono recording")
    wave = wave[:, 0]
    if rate != sample_rate:
        factor = math.gcd(rate, sample_rate)
        wave = resample_poly(wave, sample_rate // factor, rate // factor)
    peak = float(np.abs(wave).max()) if wave.size else 0.0
    if peak < 1e-4:
        raise ValueError("silent recording")
    return (PEAK * wave / peak).astype(np.float32)


def records(source):
    import pyarrow.parquet as pq
    for batch in pq.ParquetFile(source).iter_batches(batch_size=16):
        yield from batch.to_pylist()


def import_rows(inputs, output, config, styles, validation_permille, test_permille, min_seconds):
    """Returns ``(entries by split, reasons rows were left out)``."""
    audio_dir = output / "audio"
    audio_dir.mkdir(parents=True, exist_ok=True)
    entries, left_out, seen = {split: [] for split in SPLITS}, Counter(), set()
    for source in inputs:
        for row in records(source):
            try:
                identifier, text, style = row.get("filename"), row.get("text"), row.get("style")
                if not isinstance(identifier, str) or not identifier or "/" in identifier:
                    raise ValueError("missing id")
                if identifier in seen:
                    raise ValueError("duplicate id")
                if style not in styles:
                    raise ValueError("style not selected")
                voice = str(row.get("gender", "")).lower()
                if voice not in config.speakers:
                    raise ValueError("unknown voice")
                if not isinstance(text, str) or not text.strip():
                    raise ValueError("empty text")
                try:
                    tokens = phonemize(text)
                except ValueError:
                    raise ValueError("nothing to pronounce") from None
                if tokens.unknown:
                    raise ValueError("letters outside Sanskrit")
                if len(tokens) > config.max_tokens:
                    raise ValueError("too many tokens")
                target = audio_dir / (identifier + ".flac")
                if not target.is_file():
                    recording = row.get("audio")
                    if not isinstance(recording, dict) or recording.get("bytes") is None:
                        raise ValueError("no audio")
                    wave = convert(recording["bytes"], config.sample_rate)
                    if len(wave) < min_seconds * config.sample_rate:
                        raise ValueError("too short")
                    if math.ceil(len(wave) / config.hop) > config.max_frames:
                        raise ValueError("too long")
                    temporary = audio_dir / (identifier + ".flac.tmp")
                    sf.write(temporary, wave, config.sample_rate, format="FLAC", subtype="PCM_16")
                    os.replace(temporary, target)
            except ValueError as error:
                left_out[str(error)] += 1
                continue
            seen.add(identifier)
            split = split_of(tokens.symbols, validation_permille, test_permille)
            entries[split].append({"id": identifier, "split": split, "voice_id": voice, "text": text,
                                   "audio": f"audio/{identifier}.flac", "origin": style, "source_id": identifier,
                                   "source_license": SOURCE_LICENSE, "source_url": SOURCE_URL})
    return entries, left_out


def main(arguments=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--inputs", nargs="+", type=Path, required=True, help="Parquet shards of Rasa's Sanskrit configuration")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--styles", nargs="+", default=list(NEUTRAL_STYLES))
    parser.add_argument("--validation-permille", type=int, default=20, help="Share of sentences held out for validation")
    parser.add_argument("--test-permille", type=int, default=20, help="Share of sentences held out for testing")
    parser.add_argument("--min-seconds", type=float, default=0.5)
    args = parser.parse_args(arguments)
    if min(args.validation_permille, args.test_permille) < 0 or args.validation_permille + args.test_permille >= 1000:
        parser.error("held-out shares must be non-negative and leave sentences for training")
    config = Config.from_dict(json.loads(args.config.read_text())) if args.config else Config()
    identity = {"styles": sorted(args.styles), "validation_permille": args.validation_permille, "test_permille": args.test_permille,
                "min_seconds": args.min_seconds, "sample_rate": config.sample_rate, "speakers": list(config.speakers)}
    summary_path = args.output / "rasa.json"
    if summary_path.exists() and json.loads(summary_path.read_text())["identity"] != identity:
        raise ValueError("this directory was imported with other settings; use a new directory")
    entries, left_out = import_rows(sorted(args.inputs), args.output, config, set(args.styles), args.validation_permille,
                                    args.test_permille, args.min_seconds)
    for split in SPLITS:
        temporary = args.output / (split + ".jsonl.tmp")
        temporary.write_text("".join(json.dumps(entry, ensure_ascii=False) + "\n" for entry in entries[split]), encoding="utf-8")
        temporary.replace(args.output / (split + ".jsonl"))
    summary = {"identity": identity, "sources": [source.name for source in sorted(args.inputs)],
               "kept": {split: dict(Counter(entry["voice_id"] for entry in entries[split])) for split in SPLITS},
               "left_out": dict(sorted(left_out.items()))}
    atomic_json(summary_path, summary)
    print(json.dumps(summary, ensure_ascii=False))
    if not entries["train"]:
        raise SystemExit("no usable recordings; see the reasons above")


if __name__ == "__main__":
    main()
