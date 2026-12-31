import gzip, json, math, struct, unicodedata, wave, re
from pathlib import Path
import numpy as np
import onnxruntime as ort

D = Path('/tmp/te_run')

def half_to_float(u16):
    return np.frombuffer(np.asarray(u16, dtype='<u2').tobytes(), dtype='<f2').astype(np.float32)

def expand_weights(packed):
    raw = bytearray(packed)
    hb = struct.unpack_from('<I', raw, 0)[0]
    header = json.loads(bytes(raw[4:4+hb]))
    entries = header['entries']
    if header.get('shuffled'):
        restored = bytearray(raw)
        offset = 4 + hb
        for fmt, off, decoded_bytes, length in entries:
            codes = 0
            if fmt in ('int8', 'int4'):
                groups = (decoded_bytes // 4 + header['groupSize'] - 1) // header['groupSize']
                codes = groups * header['groupSize'] // (2 if fmt == 'int4' else 1)
            width = 4 if fmt == 'raw' else 2
            count = (length - codes) // width
            start = offset + codes
            seg = np.frombuffer(bytes(raw), dtype=np.uint8, count=count*width, offset=start).reshape(width, count).T.reshape(-1)
            restored[start:start+count*width] = seg.tobytes()
            offset += length
        assert offset == len(raw), (offset, len(raw))
        raw = restored
        header = json.loads(bytes(raw[4:4+hb]))
        entries = header['entries']
    out = bytearray(header['rawBytes'])
    pos = 4 + hb
    for fmt, off, decoded_bytes, length in entries:
        if fmt == 'raw':
            out[off:off+length] = raw[pos:pos+length]
        else:
            count = decoded_bytes // 4
            if fmt == 'fp16':
                u16 = np.frombuffer(bytes(raw), dtype='<u2', count=count, offset=pos)
                out[off:off+decoded_bytes] = half_to_float(u16).astype('<f4').tobytes()
            else:
                cpb = 2 if fmt == 'int4' else 1
                groups = (count + header['groupSize'] - 1) // header['groupSize']
                scales_pos = pos + groups * header['groupSize'] // cpb
                scales = half_to_float(np.frombuffer(bytes(raw), dtype='<u2', count=groups, offset=scales_pos))
                arr = np.empty(count, dtype='<f4')
                gs = header['groupSize']
                for g in range(groups):
                    a = g * gs; b = min(a + gs, count)
                    if fmt == 'int8':
                        codes = np.frombuffer(bytes(raw), dtype=np.int8, count=b-a, offset=pos+a)
                        arr[a:b] = codes.astype(np.float32) * scales[g]
                    else:
                        nbytes = (b - a + 1) // 2
                        packed_codes = np.frombuffer(bytes(raw), dtype=np.uint8, count=nbytes, offset=pos+(a//2))
                        lo = (packed_codes & 15).astype(np.int8) - 8
                        hi = ((packed_codes >> 4) & 15).astype(np.int8) - 8
                        codes = np.empty(b-a, dtype=np.int8)
                        codes[0::2] = lo[:len(codes[0::2])]
                        codes[1::2] = hi[:len(codes[1::2])]
                        arr[a:b] = codes.astype(np.float32) * scales[g]
                out[off:off+decoded_bytes] = arr.tobytes()
        pos += length
    assert pos == len(raw), (pos, len(raw))
    return bytes(out)

def prep_assets():
    raw = gzip.decompress(Path('/tmp/te_model.weights.gz').read_bytes())
    weights = expand_weights(raw)
    (D / 'voice.weights').write_bytes(weights)
    for name in ['voice.onnx.gz']:
        (D / name[:-3]).write_bytes(gzip.decompress(Path('/tmp/te_' + name).read_bytes()))
    for name in ['g2p-encode.onnx.gz', 'g2p-decode.onnx.gz']:
        (D / name[:-3]).write_bytes(gzip.decompress(Path('/tmp/te_' + name).read_bytes()))
    print('weights bytes', len(weights), 'rawBytes', struct.unpack_from('<I', raw, 4)[0])

def setup():
    prep_assets()
    so = ort.SessionOptions(); so.intra_op_num_threads = 4; so.inter_op_num_threads = 1
    voice = ort.InferenceSession(str(D / 'voice.onnx'), sess_options=so, providers=['CPUExecutionProvider'])
    enc = ort.InferenceSession(str(D / 'g2p-encode.onnx'), sess_options=so, providers=['CPUExecutionProvider'])
    dec = ort.InferenceSession(str(D / 'g2p-decode.onnx'), sess_options=so, providers=['CPUExecutionProvider'])
    frontend = json.loads(gzip.decompress(Path('/tmp/te_frontend.json.gz').read_bytes()))
    return voice, enc, dec, frontend

def predict_word(word, frontend, enc, dec):
    chars = list(word)
    if len(chars) > 64:
        return []
    source = np.array([[1] + [frontend['graphemes'].get(c, 3) for c in chars] + [2]], dtype=np.int64)
    memory, keys, hidden = enc.run(None, {'source': source})
    # get output names to map properly
    out_names = [o.name for o in enc.get_outputs()]
    memory, keys, hidden = enc.run(None, {'source': source})
    token = np.array([[1]], dtype=np.int64)
    state = hidden
    result = []
    for _ in range((len(chars)+2)*2 + 4):
        outputs = dec.run(None, {'token': token, 'memory': memory, 'keys': keys, 'hidden': state})
        names = [o.name for o in dec.get_outputs()]
        d = dict(zip(names, outputs))
        pid = int(d['phone'].reshape(-1)[0])
        state = d['state']
        token = d['phone']
        if pid == 2:
            return result
        if frontend.get('language') == 'bn':
            result.append([frontend['phoneIds'][pid], 0])
        else:
            result.append([frontend['phoneIds'][pid], frontend['phoneStress'][pid]])
    return result

def language_phones(sentence, frontend, enc, dec):
    tokens = [frontend['special']['bos']]
    stress = [0]
    unknown = []
    has_word = False
    marks = set(frontend['marks'].values())
    normalized = unicodedata.normalize('NFC', sentence).lower()
    # match letters/marks with optional apostrophe, or any non-space
    pat = re.compile(r"[\w\u0300-\u036f']+|[^\s]", re.UNICODE)
    for m in pat.finditer(normalized):
        word = m.group(0)
        mark = {'।': '.', '॥': '.', '-': '—'}.get(word, word)
        if mark in frontend['marks']:
            tokens.append(frontend['marks'][mark]); stress.append(0)
        elif re.match(r'^[^\W\d_]', word, re.UNICODE):
            if len(tokens) > 1 and tokens[-1] not in marks:
                tokens.append(frontend['special']['space']); stress.append(0)
            if word in frontend['lexicon']:
                phones = frontend['lexicon'][word]
            else:
                phones = predict_word(word, frontend, enc, dec)
            if not phones:
                unknown.append(word)
            for phone, accent in (phones if phones else [[frontend['special']['unknown'], 0]]):
                tokens.append(int(phone)); stress.append(int(accent))
            has_word = has_word or bool(phones)
    tokens.append(frontend['special']['eos']); stress.append(0)
    return tokens, stress, unknown, has_word

def synthesize(text, voice, frontend, enc, dec, speed=1.0):
    if not re.search(r'[।॥.!?…,;:]$', text):
        text = text + '.'
    tokens, stress, unknown, has_word = language_phones(text, frontend, enc, dec)
    if not has_word:
        raise RuntimeError('no words')
    ins = {i.name: i for i in voice.get_inputs()}
    def i64(v, shape=None):
        arr = np.array(v, dtype=np.int64)
        if shape: arr = arr.reshape(shape)
        return arr
    feeds = {
        'tokens': i64(tokens, [1, len(tokens)]),
        'stress': i64(stress, [1, len(stress)]),
        'voice': i64([0], [1]),
        'speed': np.array([speed], dtype=np.float32),
        'pitch_shift': np.array([0.0], dtype=np.float32),
        'pitch_range': np.array([1.0], dtype=np.float32),
    }
    # keep only names graph expects
    feeds = {k: v for k, v in feeds.items() if k in ins}
    audio = voice.run(None, feeds)[0].reshape(-1).astype(np.float32)
    return audio, tokens, stress, unknown

def kn_to_te(text):
    te_by_name = {}
    for cp in range(0x0C00, 0x0C80):
        ch = chr(cp)
        try: te_by_name[unicodedata.name(ch)] = ch
        except ValueError: pass
    out = []
    for ch in text:
        try:
            name = unicodedata.name(ch)
        except ValueError:
            out.append(ch); continue
        if name.startswith('KANNADA '):
            tname = 'TELUGU ' + name[len('KANNADA '):]
            if tname in te_by_name:
                out.append(te_by_name[tname]); continue
            print('unmapped', ch, name)
        out.append(ch)
    return ''.join(out)

def write_wav(path, audio, sr=24000):
    peak = float(np.abs(audio).max())
    if peak > 0.99:
        audio = audio * (0.99 / peak)
    pcm = np.clip(audio * 32767, -32768, 32767).astype('<i2')
    with wave.open(path, 'wb') as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(sr)
        w.writeframes(pcm.tobytes())

if __name__ == '__main__':
    import sys
    voice, enc, dec, frontend = setup()
    print('voice inputs', [(i.name, i.shape, i.type) for i in voice.get_inputs()])
    print('voice outputs', [(o.name, o.shape, o.type) for o in voice.get_outputs()])
    print('enc inputs', [(i.name, i.shape) for i in enc.get_inputs()], 'outputs', [(o.name, o.shape) for o in enc.get_outputs()])
    print('dec inputs', [(i.name, i.shape) for i in dec.get_inputs()], 'outputs', [(o.name, o.shape) for o in dec.get_outputs()])
    tests = [
        ('telugu_native', 'ఎలా ఉన్నావు?'),
        ('kn_sentence', kn_to_te('ನಮಸ್ಕಾರ, ಇದು ಕನ್ನಡ ಪರೀಕ್ಷೆ.')),
        ('kn_sentence2', kn_to_te('ಭಾರತ ಎಲ್ಲೆ ಏಳು ಒಂದು ಓಡು.')),
        ('kn_sentence3', kn_to_te('ಬೆಂಗಳೂರು ಶ್ರೀ ಕ್ಷೇತ್ರ ಜ್ಞಾನ.')),
    ]
    for name, text in tests:
        print('\n==', name, text)
        audio, tokens, stress, unknown = synthesize(text, voice, frontend, enc, dec)
        print('tokens', tokens)
        print('stress', stress)
        print('unknown', unknown)
        print('duration', len(audio)/24000, 'peak', float(np.abs(audio).max()), 'finite', bool(np.isfinite(audio).all()))
        write_wav(f'/tmp/te_run/{name}.wav', audio)
