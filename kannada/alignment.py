"""Phoneme/viseme timelines and prosody export for Kannada inference."""

import csv
import json
import math
from pathlib import Path

VISEMES = {
    "a": "open", "A": "open",
    "i": "front", "I": "front", "e": "front", "e_short": "front", "E": "front",
    "u": "round", "U": "round", "o": "round", "o_short": "round", "O": "round",
    "f": "labiodental", "v": "labiodental",
    "p": "bilabial", "b": "bilabial", "m": "bilabial", "M": "bilabial",
    "t": "dental", "d": "dental", "n": "dental", "l": "dental",
    "s": "dental", "z": "dental", "S": "dental",
    "w": "retroflex", "q": "retroflex", "R": "retroflex", "L": "retroflex",
    "k": "velar", "g": "velar", "N": "velar",
    "c": "palatal", "j": "palatal", "Y": "palatal",
    "h": "glottal", "H": "glottal",
    "r": "trill",
    # remaining symbols are pauses/marks/unknown
}


def viseme_for(symbol):
    return VISEMES.get(symbol, "sil")


def _span(start_frame, end_frame, hop, sr):
    return {
        "start_frame": start_frame,
        "end_frame": end_frame,
        "start_sample": start_frame * hop,
        "end_sample": end_frame * hop,
        "start": start_frame * hop / sr,
        "end": end_frame * hop / sr,
    }


def build_alignment(phones, details, config, language="kn", voice="", text="", units="both", include_prosody=True):
    """Build token spans, merged viseme spans and per-frame prosody."""
    hop, sr = config.hop, config.sample_rate
    durs = [int(d) for d in details["durations"][0].detach().cpu().tolist()]
    total_frames = sum(durs)
    phonemes, visemes = [], []
    frame = 0
    for i, (symbol, weight, n_frames) in enumerate(zip(phones.symbols, phones.weight, durs)):
        start, end = frame, frame + n_frames
        item = {"index": i, "symbol": symbol, "weight": int(weight), **_span(start, end, hop, sr)}
        if units in ("phonemes", "both"):
            phonemes.append(item)
        if n_frames > 0:
            vis = viseme_for(symbol)
            if visemes and visemes[-1]["viseme"] == vis:
                prev = visemes[-1]
                prev["end_frame"] = end
                prev["end_sample"] = end * hop
                prev["end"] = end * hop / sr
                prev["symbols"].append(symbol)
            else:
                visemes.append({"index": len(visemes), "viseme": vis, "symbols": [symbol], **_span(start, end, hop, sr)})
        frame = end
    data = {
        "language": language,
        "voice": voice,
        "text": text,
        "sample_rate": sr,
        "hop_samples": hop,
        "frame_rate": sr / hop,
        "duration_seconds": total_frames * hop / sr,
        "frames": total_frames,
        "samples": total_frames * hop,
    }
    if units in ("phonemes", "both"):
        data["phonemes"] = phonemes
    if units in ("visemes", "both"):
        data["visemes"] = visemes
    if include_prosody:
        pro = details["prosody"][0, :total_frames].detach().cpu().tolist()
        rows = []
        for t, (log_f0, voiced_logit, energy) in enumerate(pro):
            voiced = voiced_logit > 0
            p = max(-2.0, min(1.5, float(log_f0)))
            e = max(-4.5, min(3.0, float(energy)))
            f0 = min(config.f0_max, max(config.f0_min, config.pitch_reference_hz * math.exp(p))) if voiced else 0.0
            rows.append({
                "frame": t,
                "time": t * hop / sr,
                "f0_hz": round(f0, 4),
                "voiced": bool(voiced),
                "energy": round(e, 5),
                "log_f0": round(p, 6),
                "voiced_logit": round(float(voiced_logit), 5),
                "energy_log": round(float(energy), 6),
            })
        data["prosody"] = rows
    return data


def _infer_format(path, fmt, allowed):
    if fmt and fmt != "auto":
        if fmt not in allowed:
            raise ValueError(f"unsupported format {fmt!r}; choose from {', '.join(allowed)}")
        return fmt
    suffix = str(path).lower()
    if suffix.endswith(".json"):
        return "json"
    if suffix.endswith(".srt"):
        return "srt"
    if suffix.endswith(".vtt"):
        return "vtt"
    if suffix.endswith(".textgrid") or suffix.endswith(".tg"):
        return "textgrid"
    if suffix.endswith(".tsv"):
        return "tsv"
    if suffix.endswith(".csv"):
        return "csv"
    return allowed[0]


def _timestamp(value, decimal=","):
    ms = round(value * 1000)
    h, rem = divmod(ms, 3600000)
    m, rem = divmod(rem, 60000)
    s, ms = divmod(rem, 1000)
    return f"{h:02d}:{m:02d}:{s:02d}{decimal}{ms:03d}"


def _write_cues(path, rows, kind, decimal):
    lines = []
    if kind == "vtt":
        lines.append("WEBVTT")
        lines.append("")
    for i, row in enumerate(rows, 1):
        label = row.get("symbol") or row.get("viseme") or ""
        if "viseme" in row and "symbol" in row:
            label = f"{row['symbol']} [{row['viseme']}]"
        if kind == "vtt":
            lines.append(f"{i}")
        lines.append(f"{_timestamp(row['start'], decimal)} --> {_timestamp(row['end'], decimal)}")
        lines.append(str(label))
        lines.append("")
    Path(path).write_text("\n".join(lines), encoding="utf-8")


def _textgrid_escape(s):
    return str(s).replace('"', '""')


def _write_textgrid(path, data, total_seconds):
    tiers = []
    if "phonemes" in data:
        rows = [r for r in data["phonemes"] if r["end"] > r["start"]]
        tiers.append(("phonemes", rows, "symbol"))
    if "visemes" in data:
        rows = [r for r in data["visemes"] if r["end"] > r["start"]]
        tiers.append(("visemes", rows, "viseme"))
    out = ['File type = "ooTextFile"', 'Object class = "TextGrid"', "", "xmin = 0", f"xmax = {total_seconds}", "tiers? <exists>", f"size = {len(tiers)}", "item []:"]
    for ti, (name, rows, key) in enumerate(tiers, 1):
        out += [f"    item [{ti}]:", '        class = "IntervalTier"', f'        name = "{name}"',
                "        xmin = 0", f"        xmax = {total_seconds}", f"        intervals: size = {len(rows)}"]
        for ri, row in enumerate(rows, 1):
            out += [f"        intervals [{ri}]:", f"            xmin = {row['start']}", f"            xmax = {row['end']}",
                    f'            text = "{_textgrid_escape(row[key])}"']
    Path(path).write_text("\n".join(out) + "\n", encoding="utf-8")


def write_alignment(path, data, fmt="auto", units="both"):
    path = Path(path)
    fmt = _infer_format(path, fmt, ("json", "srt", "vtt", "textgrid", "csv", "tsv"))
    path.parent.mkdir(parents=True, exist_ok=True)
    if fmt == "json":
        path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        return fmt
    if fmt in ("srt", "vtt"):
        rows = []
        if units == "both":
            # One cue track: phoneme symbol with its viseme class in brackets.
            rows = [{"start": r["start"], "end": r["end"], "symbol": f"{r['symbol']} [{viseme_for(r['symbol'])}]"}
                    for r in data.get("phonemes", []) if r["end"] > r["start"]]
        elif units == "phonemes":
            rows = [{"start": r["start"], "end": r["end"], "symbol": r["symbol"]}
                    for r in data.get("phonemes", []) if r["end"] > r["start"]]
        else:
            rows = [{"start": r["start"], "end": r["end"], "viseme": r["viseme"]}
                    for r in data.get("visemes", []) if r["end"] > r["start"]]
        rows.sort(key=lambda r: (r["start"], r["end"]))
        _write_cues(path, rows, fmt, "," if fmt == "srt" else ".")
        return fmt
    if fmt == "textgrid":
        _write_textgrid(path, data, data["duration_seconds"])
        return fmt
    # CSV / TSV
    separator = "\t" if fmt == "tsv" else ","
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream, delimiter=separator)
        writer.writerow(["unit_type", "index", "label", "start_frame", "end_frame", "start_sample", "end_sample", "start_seconds", "end_seconds"])
        if "phonemes" in data:
            for r in data["phonemes"]:
                writer.writerow(["phoneme", r["index"], r["symbol"], r["start_frame"], r["end_frame"], r["start_sample"], r["end_sample"], r["start"], r["end"]])
        if "visemes" in data:
            for r in data["visemes"]:
                writer.writerow(["viseme", r["index"], r["viseme"], r["start_frame"], r["end_frame"], r["start_sample"], r["end_sample"], r["start"], r["end"]])
    return fmt


def write_prosody(path, data, fmt="auto"):
    path = Path(path)
    fmt = _infer_format(path, fmt, ("json", "csv", "tsv"))
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = data.get("prosody", [])
    if fmt == "json":
        path.write_text(json.dumps({"language": data["language"], "voice": data["voice"], "sample_rate": data["sample_rate"],
                                    "hop_samples": data["hop_samples"], "frames": data["frames"], "prosody": rows},
                                   ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        return fmt
    sep = "\t" if fmt == "tsv" else ","
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream, delimiter=sep)
        writer.writerow(["frame", "time", "f0_hz", "voiced", "energy", "log_f0", "voiced_logit", "energy_log"])
        for r in rows:
            writer.writerow([r["frame"], r["time"], r["f0_hz"], int(r["voiced"]), r["energy"], r["log_f0"], r["voiced_logit"], r["energy_log"]])
    return fmt
