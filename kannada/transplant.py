"""Start Alpa from tiny-voca's published English weights instead of from random ones.

tiny-voca and Alpa share one architecture, so every layer is copied as it is. Only the tables
that depend on the language are rewritten, by lookup and without any training:

* each Sanskrit phoneme takes the row of its nearest English phoneme (``NEAREST``);
* laghu takes the row of an unstressed vowel and guru that of primary stress;
* the English voices become the starting points of Alpa's voices, in order.

The result reads Sanskrit at once, with an English accent and in tiny-voca's voices. Aspirated
stops need no row of their own, because the front end writes them as the plain stop followed by
``h``. Sounds English lacks start out identical to their neighbours (a retroflex equals the
dental); training on Sanskrit recordings is what separates them, and it needs far fewer steps
than training from random weights.

The output is a step-0 training checkpoint. Branch from it with:

    python -m alpa.train --init-from START --new-data ...

A model started this way derives from tiny-voca's weights (Muhammed Nazeem, Apache-2.0) and
must say so; see THIRD_PARTY_NOTICES.md.
"""

import argparse
import hashlib
import json
from pathlib import Path
import torch

from .config import CHECKPOINT_FORMAT, Config
from .text import SYMBOLS, frontend_fingerprint

# Alpa symbol -> tiny-voca symbol whose row it starts from.
NEAREST = {
    "<pad>": "<pad>", "<bos>": "<bos>", "<eos>": "<eos>", "<sp>": "<sp>", "<unk>": "<unk>",
    ",": ",", "?": "?", "!": "!", "|": ".", "||": ".", "<yati>": ",",
    "a": "ʌ", "A": "ɑː", "i": "ɪ", "I": "iː", "u": "ʊ", "U": "uː", "f": "ɚ", "e": "eɪ", "E": "aɪ", "o": "oː", "O": "aʊ",
    "k": "k", "g": "ɡ", "N": "ŋ", "c": "tʃ", "j": "dʒ", "Y": "n", "w": "t", "q": "d", "R": "n", "t": "t", "d": "d", "n": "n",
    "p": "p", "b": "b", "m": "m", "y": "j", "r": "ɾ", "l": "l", "v": "v",
    "S": "ʃ", "z": "ʃ", "s": "s", "h": "h", "M": "m", "H": "h",
}
# Row of the stress table that each syllable weight starts from: none, laghu, guru.
WEIGHT_FROM_STRESS = (0, 0, 1)
# Settings that may differ between the two models; every other one must be equal.
LANGUAGE_SETTINGS = ("speakers", "vocab_size")


def transplant(source, config):
    """Alpa model weights built from a tiny-voca inference checkpoint (a dict as
    loaded from its ``.pt`` file). Raises ``ValueError`` when the two do not fit."""
    theirs = source["config"]
    different = sorted(key for key, value in config.to_dict().items()
                       if key not in LANGUAGE_SETTINGS and theirs.get(key) != value)
    if different:
        raise ValueError(f"the source model has another architecture or audio format: {different}")
    if len(theirs["speakers"]) != len(config.speakers):
        raise ValueError(f"the source has {len(theirs['speakers'])} voices; this configuration has {len(config.speakers)}")
    english = {symbol: index for index, symbol in enumerate(source["frontend"]["symbols"])}
    missing = sorted({NEAREST[symbol] for symbol in SYMBOLS} - set(english))
    if missing:
        raise ValueError(f"the source model lacks the phonemes {missing}")
    weights = {}
    for name, tensor in source["model"].items():
        if name == "tokens.weight":
            weights[name] = torch.stack([tensor[english[NEAREST[symbol]]] for symbol in SYMBOLS])
        elif name == "stress.weight":
            weights["syllable_weight.weight"] = tensor[list(WEIGHT_FROM_STRESS)].clone()
        else:
            weights[name] = tensor.clone()
    return weights


def starting_checkpoint(source, config, origin):
    """A step-0 checkpoint that ``alpa.train --init-from ... --new-data`` accepts. It
    holds only the model: the trainer starts its own optimizer, mel head and critics."""
    from .model import Alpa
    weights = transplant(source, config)
    Alpa(config).load_state_dict(weights, strict=True)      # every tensor present, with the right shape
    return {"format_version": CHECKPOINT_FORMAT, "config": config.to_dict(), "frontend": frontend_fingerprint(),
            "annotation": "transplant", "step": 0, "datasets": [], "recipe": {"gan_start": 0},
            "system": {"model." + name: tensor for name, tensor in weights.items()}, "origin": origin}


def main(arguments=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--source", type=Path, required=True, help="tiny-voca.pt from https://huggingface.co/n4ze3m/tiny-voca")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--config", type=Path)
    args = parser.parse_args(arguments)
    config = Config.from_dict(json.loads(args.config.read_text())) if args.config else Config()
    source = torch.load(args.source, map_location="cpu", weights_only=True)
    origin = {"model": "tiny-voca", "sha256": hashlib.sha256(args.source.read_bytes()).hexdigest(), "step": int(source.get("step", 0)),
              "voices": dict(zip(config.speakers, source["config"]["speakers"]))}
    checkpoint = starting_checkpoint(source, config, origin)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix(args.output.suffix + ".tmp")
    torch.save(checkpoint, temporary)
    temporary.replace(args.output)
    print(json.dumps({"output": str(args.output), "tensors": len(checkpoint["system"]), **origin}, ensure_ascii=False))


if __name__ == "__main__":
    main()
