"""Export a training snapshot (or inference checkpoint) to inference format."""

import argparse
import sys
from pathlib import Path
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from kannada.config import Config
from kannada.model import Alpa
from kannada.train import export_model


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--step", type=int)
    args = parser.parse_args()
    state = torch.load(args.input, map_location="cpu", weights_only=True)
    model = Alpa(Config.from_dict(state["config"]))
    if "model" in state:
        model.load_state_dict(state["model"])
    else:
        model.load_state_dict({k[len("model."):]: v for k, v in state["system"].items() if k.startswith("model.")})
    step = args.step if args.step is not None else int(state.get("step", 0))
    export_model(model, args.output, step, state.get("annotation"))
    print(f"exported {args.output} step={step}")


if __name__ == "__main__":
    main()
