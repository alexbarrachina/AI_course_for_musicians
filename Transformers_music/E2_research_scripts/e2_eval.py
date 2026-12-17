"""Measure a checkpoint: chord gain (teacher forcing) and 20 generated choruses per prompt.
python e2_eval.py E2c_music_GPT_jazz.ipynb CKPT.pt KEY ONE_KEY_DATA.txt [gain|gen|both] [T] [n_samples]
KEY: 'best' or a step. ONE_KEY_DATA: original-key file in the model's own notation
(E2, E2b: jazz_abc.txt; E2c: jazz_abc_explicit.txt). T: context used for the chord gain."""
import json, math, random, re, sys
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
nb, ckpt, key, data = sys.argv[1:5]
what = sys.argv[5] if len(sys.argv) > 5 else 'both'
T = int(sys.argv[6]) if len(sys.argv) > 6 else 256
N = int(sys.argv[7]) if len(sys.argv) > 7 else 20
device = torch.device('cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu')
cells = [''.join(c['source']) for c in json.load(open(nb))['cells']]
cell = lambda p: next(c for c in cells if c.startswith(p))
exec(cell('#@title Helper 2').replace('from IPython.display import HTML, display', ''))   # check_abc, make_prompt, ...
exec(cell('class CausalSelfAttention'))
run = torch.load(ckpt, map_location='cpu', weights_only=False)
model = MusicGPT(**run['config']).to(device).eval()
model.load_state_dict(run['checkpoints'][int(key) if key.isdigit() else key])
l2n = {c: i for i, c in enumerate(run['vocab'])}; number2letter = dict(enumerate(run['vocab']))
encode = lambda s: [l2n[c] for c in s]
exec(cell('@torch.no_grad()\ndef generate'))
solo_of = lambda t: re.search(r'^T:(.*)$', t, re.M).group(1) + ' / ' + re.search(r'^C:(.*)$', t, re.M).group(1)
tunes = open(data).read().strip().split('\n\n')
solos = sorted(set(map(solo_of, tunes))); random.Random(42).shuffle(solos)
val = [t for t in tunes if solo_of(t) in set(solos[:len(solos) // 10])]
NAT = dict(C=0, D=2, E=4, F=5, G=7, A=9, B=11)
pc = lambda s: (NAT[s[0]] + {'#': 1, 'b': -1, '': 0}[s[1:]]) % 12
FLAT = 'C Db D Eb E F Gb G Ab A Bb B'.split()
body_at = lambda t: t.index('\n', t.index('\nK:') + 1) + 1

# ---- 1. chord gain: bits per note lost when every chord symbol moves k semitones (melody unchanged)
def move_chords(t, k):
    def rep(m):
        c = re.match(r'([A-G][#b]?)([^/]*)(?:/([A-G][#b]?))?$', m.group(1))
        if not c: return m.group(0)                                        # N.C.
        bass = '/' + FLAT[(pc(c.group(3)) + k) % 12] if c.group(3) else ''
        return '"' + FLAT[(pc(c.group(1)) + k) % 12] + c.group(2) + bass + '"'
    return t[:body_at(t)] + re.sub(r'"([^"\n]*)"', rep, t[body_at(t):])    # k = 0 only respells with flats

@torch.no_grad()
def char_logprobs(texts, T, chunk):
    out = [np.full(len(t), np.nan) for t in texts]
    jobs = [(i, max(0, c + chunk - 1 - T), c, min(c + chunk, len(t))) for i, t in enumerate(texts) for c in range(1, len(t), chunk)]
    bs = 96 if T <= 256 else 16
    for b in range(0, len(jobs), bs):
        x = torch.zeros(len(jobs[b:b + bs]), T, dtype=torch.long)
        for r, (i, s, _, _) in enumerate(jobs[b:b + bs]):
            ids = encode(texts[i][s:s + T]); x[r, :len(ids)] = torch.tensor(ids)
        lp = F.log_softmax(model(x.to(device)).float(), -1).cpu().numpy()
        for r, (i, s, c, e) in enumerate(jobs[b:b + bs]):
            for p in range(c, e): out[i][p] = lp[r, p - 1 - s, l2n[texts[i][p]]]
    return out

def bits_per_note(texts):                              # only the pitch characters (accidental, letter, octave) count
    tok = re.compile(r'"[^"\n]*"|(?P<pitch>(?:\^\^|__|[_=^])?[A-Ga-g][,\']*)|.', re.S)
    res = []
    for t, lp in zip(texts, char_logprobs(texts, T, 128 if T <= 256 else 256)):
        res.append(np.array([-lp[m.start():m.end()].sum() / math.log(2) for m in tok.finditer(t, body_at(t)) if m.group('pitch')]))
    return res

if what in ('gain', 'both'):
    vv = [t for t in val if set(t) <= set(l2n)]
    bits = {k: bits_per_note([move_chords(t, k) for t in vv]) for k in range(12)}
    gain = {k: float(np.mean(np.concatenate([a - b for a, b in zip(bits[k], bits[0])]))) for k in range(1, 12)}
    print(f"chord gain {np.mean(list(gain.values())):.3f} bits/note (a fourth away {(gain[5] + gain[7]) / 2:.3f}); "
          f"{np.mean(np.concatenate(bits[0])):.2f} bits/note; {len(vv)} choruses, {sum(map(len, bits[0]))} notes; T={T}", flush=True)

# ---- 2. generated choruses: bars of the right length, finished, length, duration-weighted chord tones
def chord_pcs(ch):
    m = re.match(r'([A-G][#b]?)([^/]*)', ch)
    if not m: return None
    q, r = m.group(2), pc(m.group(1))
    for names, iv in [(('mmaj', 'mM'), (0, 3, 7)), (('maj7', 'maj9', 'maj13'), (0, 4, 7, 11)), (('m7b5',), (0, 3, 6, 10)), (('dim7',), (0, 3, 6, 9)),
                      (('dim',), (0, 3, 6)), (('m6',), (0, 3, 7, 9)), (('m7', 'm9', 'm11'), (0, 3, 7, 10)), (('m',), (0, 3, 7)), (('sus',), (0, 5, 7, 10)),
                      (('6',), (0, 4, 7, 9)), (('7', '9', '13'), (0, 4, 7, 10))]:
        if q.startswith(names) and not (names == ('m',) and q.startswith('maj')): return {(r + i) % 12 for i in iv}
    return {(r + i) % 12 for i in (0, 4, 7)}

def chord_tone_share(t):
    head, body = split_abc(t); sig = abc_key_signature(head.get('K', 'C'))
    tot = hit = 0.0; cur = None; state = {}
    for m in re.finditer(r'"([^"]*)"|(\^|_|=)?([A-Ga-g])([,\']*)(\d*)(/*)(\d*)|(\|)', body):
        if m.group(1) is not None: cur = chord_pcs(m.group(1)); continue
        if m.group(8): state = {}; continue
        L, kk = m.group(3).upper(), m.group(3) + m.group(4)
        if m.group(2): state[kk] = {'^': 1, '_': -1, '=': 0}[m.group(2)]
        d = int(m.group(5)) if m.group(5) else 1
        if m.group(6): d /= int(m.group(7)) if m.group(7) else 2 ** len(m.group(6))
        if cur: tot += d; hit += d * ((NAT[L] + state.get(kk, sig[L])) % 12 in cur)
    return hit / tot if tot else float('nan')

if what in ('gen', 'both'):
    print(f'real validation choruses: chord tones {100 * np.nanmean([chord_tone_share(t) for t in val]):.0f}%')
    header = lambda name: '\n'.join(next(t for t in val if f'\nT:{name}\n' in t).split('\n')[:8]) + '\n'
    for name, prompt in [('Blue Train', header('Blue Train')), ('Blues for E2', make_prompt()), ('Ornithology', header('Ornithology'))]:
        R = []
        for seed in range(100, 100 + N):
            torch.manual_seed(seed); t = generate(model, prompt, temperature=0.8); c = check_abc(t)
            R.append((c['bar_ok'], c['finished'], c['n_bars'], chord_tone_share(t)))
        R = np.array(R, float)
        print(f'{name:13s} bars ok {100 * R[:, 0].mean():.0f}%  finished {100 * R[:, 1].mean():.0f}%  median {np.median(R[:, 2]):.0f} bars  '
              f'chord tones {100 * np.nanmean(R[:, 3]):.0f}%', flush=True)
