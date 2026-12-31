# Adapted from tiny-voca by Muhammed Nazeem, commit 28e0722 (Apache-2.0) and Alpa.
# Adds a process pool for acoustic feature extraction.

"""Acoustic feature preparation from local JSONL or HF-style Parquet shards.

Stores the waveform, log-mel, pitch/voicing and energy of each recording. It
does not tokenize text: phoneme tokens and durations are a separate, versioned
annotation layer (``kannada.annotate``), so a front-end or aligner change
never forces this expensive step to run again.

No network access: use the HF CLI separately to obtain a pinned dataset snapshot.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
import fcntl
import hashlib
import io
import json
import math
import multiprocessing
import os
from pathlib import Path
import numpy as np
import soundfile as sf
import torch
from .config import Config
from .journal import append, atomic_json, file_hash, json_safe, recover

MIN_FRAMES = 32
_WORKER_CONFIG = None


def records(source):
    if source.suffix == ".jsonl":
        with source.open(encoding="utf-8") as stream:
            for line in stream:
                if line.strip():
                    try:
                        yield json.loads(line)
                    except json.JSONDecodeError as error:
                        yield {"_input_error":str(error)}
    elif source.suffix == ".parquet":
        import pyarrow.parquet as pq
        for batch in pq.ParquetFile(source).iter_batches(batch_size=16):
            yield from batch.to_pylist()
    else:
        raise ValueError("input must be .jsonl or .parquet")


def extract(wave, config):
    import librosa
    c = config
    if wave.ndim != 1 or not np.isfinite(wave).all() or not wave.size:
        raise ValueError("expected finite mono audio")
    frames = math.ceil(len(wave)/c.hop)
    if frames < 1:
        raise ValueError("empty audio")
    if np.max(np.abs(wave)) > 1.01 or np.sqrt(np.mean(wave**2)) < 1e-5:
        raise ValueError("audio is clipped/out of range or effectively silent")
    wave = np.pad(wave, (0, frames*c.hop-len(wave))).astype(np.float32)
    spectrum = librosa.stft(wave, n_fft=c.n_fft, hop_length=c.hop, center=True, pad_mode="constant")[:, :frames]
    filters = librosa.filters.mel(sr=c.sample_rate, n_fft=c.n_fft, n_mels=c.n_mels)
    mel = np.log(np.maximum(filters @ np.abs(spectrum)**2, 1e-5)).T
    f0, voiced, _ = librosa.pyin(wave, fmin=c.f0_min, fmax=c.f0_max, sr=c.sample_rate,
                                frame_length=c.n_fft, hop_length=c.hop, center=True, pad_mode="constant")
    f0, voiced = f0[:frames], voiced[:frames]
    pitch = np.where(voiced, np.log(np.maximum(np.nan_to_num(f0, nan=200.0), 1)/200.0), 0)
    rms = librosa.feature.rms(y=wave, frame_length=c.n_fft, hop_length=c.hop, center=True, pad_mode="constant")[0, :frames]
    prosody = np.stack((pitch, voiced.astype(np.float32), np.log(np.maximum(rms, 1e-5))), axis=-1)
    return {"wave": torch.from_numpy(wave), "mel": torch.from_numpy(mel.astype(np.float32)),
            "prosody": torch.from_numpy(prosody.astype(np.float32))}


def _init_worker(config_dict):
    global _WORKER_CONFIG
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "NUMBA_NUM_THREADS"):
        os.environ[name] = "1"
    torch.set_num_threads(1)
    _WORKER_CONFIG = Config.from_dict(config_dict)


def _process_task(task, config=None):
    c = config or _WORKER_CONFIG
    try:
        if task.get("audio_bytes") is not None:
            wave, sr = sf.read(io.BytesIO(task["audio_bytes"]), dtype="float32")
        else:
            wave, sr = sf.read(task["audio"], dtype="float32")
        if sr != c.sample_rate:
            raise ValueError(f"expected {c.sample_rate} Hz; got {sr}. Resample explicitly before preparation")
        frames = math.ceil(len(wave)/c.hop)
        if not MIN_FRAMES <= frames <= c.max_frames:
            raise ValueError("audio duration outside admission limits")
        identifier = task["id"]
        name = hashlib.sha256(identifier.encode()).hexdigest() + ".pt"
        entry = {"record_key": task["record_key"], "id": identifier, "path": f"{task['split']}/{name}",
                 "acoustic": c.acoustic_fingerprint, "text_hash": hashlib.sha256(task["text"].strip().encode()).hexdigest(),
                 "text": task["text"], "speaker": task["speaker"], "source_file": task["source_file"],
                 "frames": frames, "provenance": task["provenance"]}
        json.dumps(entry, ensure_ascii=False, allow_nan=False)
        sample = extract(wave, c)
        sample.update(speaker=c.speakers.index(task["speaker"]))
        feature_dir = Path(task["feature_dir"])
        temporary = feature_dir / (name + ".tmp")
        with temporary.open("wb") as stream:
            torch.save(sample, stream)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, feature_dir / name)
        return {"ok": True, "entry": entry}
    except Exception as error:
        return {"ok": False, "record_key": task["record_key"], "id": str(task.get("id")),
                "source": task.get("source_file"), "reason": f"{type(error).__name__}: {error}"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", nargs="+", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--text-column", default="text")
    parser.add_argument("--speaker-column", default="voice_id")
    parser.add_argument("--config", type=Path)
    parser.add_argument("--split", choices=("train", "validation", "test"), required=True)
    parser.add_argument("--workers", type=int, default=1, help="Parallel extraction processes for this split")
    parser.add_argument("--resume", action="store_true", help="Skip durably accepted/rejected records from these same inputs")
    args = parser.parse_args()
    c = Config.from_dict(json.loads(args.config.read_text())) if args.config else Config()
    args.output.mkdir(parents=True, exist_ok=True)
    # Lock is held through completion or an exception. Different splits may run separately.
    with (args.output/(args.split+".lock")).open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        prepare_split(args, c)


def prepare_split(args, c):
    manifest = args.output / (args.split+".jsonl")
    rejects = args.output / (args.split+".rejected.jsonl")
    metadata_path = args.output/(args.split+".preparation.json")
    identity = {"acoustic":c.acoustic_fingerprint,
                "sources":[{"path":str(p.resolve()), "sha256":file_hash(p)} for p in args.inputs],
                "text_column":args.text_column, "speaker_column":args.speaker_column, "speakers":list(c.speakers),
                # Admission limits affect which rows finish as rejects, not tensor contents.
                "admission":{"max_frames":c.max_frames, "min_frames":MIN_FRAMES}}
    if metadata_path.exists():
        if not args.resume:
            raise FileExistsError("preparation exists; use --resume or a new directory")
        if json.loads(metadata_path.read_text())["identity"] != identity:
            raise ValueError("resume inputs, feature schema or admission limits changed")
    elif manifest.exists() or rejects.exists():
        raise ValueError("manifest has no compatible preparation metadata; use a new directory")
    feature_schema = args.output/"features.json"
    if feature_schema.exists() and json.loads(feature_schema.read_text())["fingerprint"] != c.acoustic_fingerprint:
        raise ValueError("feature schema differs from other splits in this directory")
    atomic_json(feature_schema, {"fingerprint":c.acoustic_fingerprint, "fields":c.acoustic_config})
    atomic_json(metadata_path, {"identity":identity, "complete":False})
    feature_dir = args.output / args.split
    feature_dir.mkdir(exist_ok=True)
    entries, rejected = recover(manifest), recover(rejects)
    done = {r["record_key"] for r in entries+rejected}
    seen = {r["id"] for r in entries}
    for entry in entries:
        if not (args.output/entry["path"]).is_file():
            raise ValueError(f"committed feature file is missing: {entry['path']}")
    accepted_count, rejected_count = len(entries), len(rejected)
    workers = max(1, int(getattr(args, "workers", 1)))
    batch_size = max(1, workers * 4)
    if workers > 1:
        for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "NUMBA_NUM_THREADS"):
            os.environ.setdefault(name, "1")
    context = multiprocessing.get_context("spawn") if workers > 1 else None
    pool = ProcessPoolExecutor(max_workers=workers, mp_context=context, initializer=_init_worker,
                               initargs=(c.to_dict(),)) if workers > 1 else None
    try:
        with manifest.open("a", encoding="utf-8") as accepted_stream, rejects.open("a", encoding="utf-8") as rejected_stream:
            outcomes = []

            def flush_batch():
                nonlocal accepted_count, rejected_count
                if not outcomes:
                    return
                tasks = [outcome[1] for outcome in outcomes if outcome[0] == "task"]
                if tasks:
                    if pool is not None:
                        results = list(pool.map(_process_task, tasks))
                    else:
                        results = [_process_task(task, c) for task in tasks]
                    result_iter = iter(results)
                    resolved = []
                    for outcome in outcomes:
                        resolved.append(outcome if outcome[0] != "task" else ("result", next(result_iter)))
                else:
                    resolved = outcomes
                for outcome in resolved:
                    if outcome[0] == "reject":
                        append(rejected_stream, outcome[1], sync=False)
                        rejected_count += 1
                    else:
                        result = outcome[1]
                        if result["ok"]:
                            append(accepted_stream, result["entry"], sync=False)
                            seen.add(result["entry"]["id"])
                            accepted_count += 1
                        else:
                            append(rejected_stream, {"record_key": result["record_key"], "id": result["id"],
                                                     "source": result["source"], "reason": result["reason"]}, sync=False)
                            rejected_count += 1
                accepted_stream.flush()
                rejected_stream.flush()
                outcomes.clear()

            for source_index, source in enumerate(args.inputs):
                for index, row in enumerate(records(source)):
                    record_key = f"{source_index}:{index}"
                    if record_key in done:
                        continue
                    identifier = None
                    try:
                        if not isinstance(row, dict):
                            raise ValueError("row must be an object")
                        if "_input_error" in row:
                            raise ValueError(row["_input_error"])
                        identifier = row.get("id")
                        if not isinstance(identifier, str) or not identifier:
                            raise ValueError("row must have a stable nonempty string id")
                        if identifier in seen or any(item[0] == "task" and item[1]["id"] == identifier for item in outcomes):
                            raise ValueError("duplicate id")
                        if row.get("split", args.split) != args.split:
                            raise ValueError("row split differs from --split")
                        text, speaker = row[args.text_column], row[args.speaker_column]
                        if not isinstance(text, str) or not text.strip():
                            raise ValueError("text must be a nonempty string")
                        if speaker not in c.speakers:
                            raise ValueError(f"unknown speaker {speaker!r}; expected {c.speakers}")
                        provenance = json_safe({k:row[k] for k in ("text_id", "origin", "source_id", "source_license", "source_url", "teacher_model", "reference_audio") if k in row})
                        audio = row["audio"]
                        audio_bytes = None
                        if isinstance(audio, dict):
                            if audio.get("bytes") is not None:
                                audio_bytes = audio["bytes"]
                                audio_path = None
                            else:
                                audio_path = str(source.parent / audio["path"])
                        else:
                            audio_path = str(source.parent / audio)
                    except Exception as error:
                        outcomes.append(("reject", {"record_key": record_key, "id": str(identifier), "source": str(source),
                                                    "reason": f"{type(error).__name__}: {error}"}))
                        continue
                    task = {"record_key": record_key, "id": identifier, "split": args.split, "text": text, "speaker": speaker,
                            "provenance": provenance, "source_file": str(source), "feature_dir": str(feature_dir),
                            "audio": audio_path, "audio_bytes": audio_bytes}
                    outcomes.append(("task", task))
                    if len(outcomes) >= batch_size:
                        flush_batch()
            flush_batch()
    finally:
        if pool is not None:
            pool.shutdown()
    atomic_json(metadata_path, {"identity":identity, "complete":True, "accepted":accepted_count, "rejected":rejected_count})
    print(json.dumps({"accepted":accepted_count, "rejected":rejected_count, "manifest":str(manifest)}))
    if not accepted_count:
        raise SystemExit("no usable records; inspect rejected.jsonl")


if __name__ == "__main__":
    main()
