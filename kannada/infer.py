# Adapted from tiny-voca by Muhammed Nazeem, commit 28e0722 (Apache-2.0; see LICENSES/Apache-2.0.txt
# and THIRD_PARTY_NOTICES.md). File: src/tiny_voca/infer.py. Changes for Alpa: Alpa's model and syllable weight; one
# front end, so the options for choosing between two are removed; the voice is checked against the checkpoint's own list;
# speech is polished (model.Polish) unless asked otherwise.

import argparse
from pathlib import Path
import torch
from .config import CHECKPOINT_FORMAT, Config
from .model import Alpa, Polish
from .text import frontend_fingerprint, phonemize
from .alignment import build_alignment, write_alignment, write_prosody


def load_model(path, device="cpu"):
    state = torch.load(path, map_location="cpu", weights_only=True)
    if state.get("format_version") != CHECKPOINT_FORMAT:
        raise ValueError("unsupported checkpoint format")
    if state["frontend"]["fingerprint"] != frontend_fingerprint():
        raise ValueError("checkpoint was trained with a different phoneme inventory/front end")
    model = Alpa(Config.from_dict(state["config"]))
    model.load_state_dict(state["model"], strict=True)
    return model.to(device).eval()


def speak(model, text, voice, speed=1.0, pitch_shift=0.0, seed=0, pitch_range=1.0, polish=Polish()):
    """Text -> (float waveform tensor, phonemized text). Same front end as training. ``polish=None`` gives the
    sound exactly as the network was trained to make it."""
    device = next(model.parameters()).device
    phones = phonemize(text)
    if len(phones) > model.config.max_tokens:
        raise ValueError("text is too long for one utterance; split it into sentences")
    tokens = torch.tensor([phones.ids], device=device)
    weight = torch.tensor([phones.weight], device=device)
    if voice not in model.config.speakers:
        raise ValueError(f"unknown voice {voice!r}; this model has {model.config.speakers}")
    speaker = torch.tensor([model.config.speakers.index(voice)], device=device)
    audio, lengths, details = model.synthesize(tokens, weight, torch.tensor([len(phones)], device=device), speaker, speed, pitch_shift, seed, pitch_range,
                                              polish=polish)
    if not torch.isfinite(audio).all():
        raise RuntimeError("model produced non-finite audio")
    return audio[0, :int(lengths[0])].cpu(), phones, details


def main():
    parser = argparse.ArgumentParser(description="Generate Kannada speech from a trained tiny-voca-kn inference checkpoint")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--text", required=True)
    parser.add_argument("--voice", help="One of the model's voices (default: its first)")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--speed", type=float, default=1)
    parser.add_argument("--pitch-shift", type=float, default=0, help="Added to log F0 (0.058 is about one semitone)")
    parser.add_argument("--pitch-range", type=float, default=1, help="Scale pitch movement around the utterance mean (1 = as predicted)")
    parser.add_argument("--plain", action="store_true", help="Leave out the corrections made while speaking (the sound of v0.1 as first published)")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--align", type=Path, help="Write phoneme/viseme alignment to this file")
    parser.add_argument("--align-format", default="auto", choices=("auto", "json", "srt", "vtt", "textgrid", "csv", "tsv"),
                        help="Alignment format (auto infers from --align filename)")
    parser.add_argument("--align-units", default="both", choices=("phonemes", "visemes", "both"),
                        help="Which timeline(s) to emit in the alignment file")
    parser.add_argument("--prosody", type=Path, help="Write per-frame prosody to this file")
    parser.add_argument("--prosody-format", default="auto", choices=("auto", "json", "csv", "tsv"),
                        help="Prosody format (auto infers from --prosody filename)")
    args = parser.parse_args()
    import soundfile as sf
    model = load_model(args.checkpoint, args.device)
    voice = args.voice or model.config.speakers[0]
    wave, phones, details = speak(model, args.text, voice, args.speed, args.pitch_shift, pitch_range=args.pitch_range,
                                  polish=None if args.plain else Polish())
    args.output.parent.mkdir(parents=True, exist_ok=True)
    # Floating WAV preserves output for inspection; no silent clipping or normalization.
    sf.write(args.output, wave.numpy(), model.config.sample_rate, subtype="FLOAT")
    if args.align:
        data = build_alignment(phones, details, model.config, language="kn", voice=voice, text=args.text, units=args.align_units)
        used = write_alignment(args.align, data, args.align_format, args.align_units)
        print(f"align: {args.align} ({used}, {args.align_units})")
    if args.prosody:
        data = build_alignment(phones, details, model.config, language="kn", voice=voice, text=args.text, units=args.align_units)
        used = write_prosody(args.prosody, data, args.prosody_format)
        print(f"prosody: {args.prosody} ({used})")
    print(" ".join(phones.symbols))
    print(f"Saved {len(wave)/model.config.sample_rate:.2f}s; peak={float(wave.abs().max()):.4f}")


if __name__ == "__main__":
    main()
