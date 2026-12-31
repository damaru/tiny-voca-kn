"""Measure Kannada CER/WER of model output and human recordings with IndicConformer.

Requires the IndicRecognizer helper from the multilingual-browser-tts project
(set INDIC_ASR_DIR to its directory) and IndicConformer files under
data/indic-asr/kn/ (downloaded from sulabhkatiyar/indicconformer-120m-onnx).
"""

import argparse
import json
import os
import sys
from pathlib import Path
import numpy as np
import torch
from scipy.signal import resample_poly

sys.path.insert(0, os.environ.get('INDIC_ASR_DIR', '/tmp/mbt'))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from indic_asr import IndicRecognizer
from kannada.infer import load_model, speak
from kannada.model import Alpa, Polish
from kannada.config import Config
from kannada import text as kn_text


def normal(s):
    import unicodedata
    folded = unicodedata.normalize('NFC', s).casefold()
    return ''.join(ch for ch in folded if unicodedata.category(ch)[0] in 'LMN')


def distance(a, b):
    row = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        nxt = [i]
        for j, cb in enumerate(b, 1):
            nxt.append(min(row[j] + 1, nxt[-1] + 1, row[j - 1] + (ca != cb)))
        row = nxt
    return row[-1]


def load_snapshot(path):
    state = torch.load(path, map_location='cpu', weights_only=True)
    if 'model' in state:
        model = Alpa(Config.from_dict(state['config']))
        model.load_state_dict(state['model'])
    else:
        model = Alpa(Config.from_dict(state['config']))
        model.load_state_dict({k[len('model.'):]: v for k, v in state['system'].items() if k.startswith('model.')})
    return model.to('cuda').eval()


def words(s):
    return [w for w in (normal(x) for x in s.split()) if w]


def cer_wer(rows):
    ref_chars = sum(len(normal(r['ref'])) for r in rows)
    ref_words = sum(len(words(r['ref'])) for r in rows)
    c_ed = sum(distance(normal(r['ref']), normal(r['hyp'])) for r in rows)
    w_ed = sum(distance(words(r['ref']), words(r['hyp'])) for r in rows)
    return c_ed / max(ref_chars, 1), w_ed / max(ref_words, 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--rows', type=int, default=20)
    ap.add_argument('--annotations', type=Path, default=Path('data/kn/annotations_v2'))
    ap.add_argument('--checkpoint', action='append', required=True)
    args = ap.parse_args()
    ann = args.annotations / 'annotations.json'
    meta = json.loads(ann.read_text())
    acoustic_root = Path(meta['acoustic_root'])
    rows = [json.loads(l) for l in open(args.annotations / 'test.jsonl') if l.strip()]
    # balanced by voice, deterministic
    chosen = []
    for voice in ('female', 'male'):
        group = [r for r in rows if r['speaker'] == voice]
        chosen += group[:args.rows // 2]
    print('evaluating', len(chosen), 'clips')
    rec = IndicRecognizer(Path('data/indic-asr'), 'kn', 'cpu')
    # human reference recordings
    human_waves = []
    for row in chosen:
        item = torch.load(acoustic_root / row['path'], map_location='cpu', weights_only=True)
        human_waves.append(resample_poly(item['wave'].numpy(), 2, 3).astype(np.float32))
    human_hyps = [g['hypothesis'] for g in rec.transcribe(human_waves, 'kn')]
    human = [{'id': r['id'], 'ref': r['text'], 'hyp': h} for r, h in zip(chosen, human_hyps)]
    c, w = cer_wer(human)
    print(f'HUMAN: CER={c:.2%} WER={w:.2%}')
    for ckpt in args.checkpoint:
        model = load_snapshot(ckpt)
        hyps = []
        waves = []
        for i, row in enumerate(chosen):
            with torch.inference_mode():
                wave, phones, details = speak(model, row['text'], row['speaker'], polish=Polish())
            waves.append(resample_poly(wave.numpy(), 2, 3).astype(np.float32))
            if (i + 1) % 10 == 0:
                print('synthesized', i + 1, flush=True)
        for g in rec.transcribe(waves, 'kn'):
            hyps.append(g['hypothesis'])
        pred = [{'id': r['id'], 'ref': r['text'], 'hyp': h} for r, h in zip(chosen, hyps)]
        c, w = cer_wer(pred)
        print(f'{ckpt}: CER={c:.2%} WER={w:.2%}')
        for r in pred[:3]:
            print('REF', r['ref'][:80]); print('HYP', r['hyp'][:80])


if __name__ == '__main__':
    main()
