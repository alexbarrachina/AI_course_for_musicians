"""
Question: what limits the E2d baroque model: does it use the bass and the figures, and how do its melodies differ from real ones?
Data: the validation tunes of the notebook (48, never trained on; same split as the notebook). Real music is the reference.
Methods: (1) bits per melody note under teacher forcing, with the real bass, with figures removed, and with the bass bars of other
  bars of the same tune ("wrong bass"). The difference is how much the model uses them.
  (2) generation over the real bass of validation movements (the notebook's generate_over), at several temperatures: bars, strong-beat fit,
  rhythm, intervals, copied text; the same numbers for the real melodies of those bars.
Run:  python e2d_eval.py NOTEBOOK CHECKPOINT KEY   (KEY: best or a step)   about 70 s on the M1
Results: e2d_eval__2026-11-24.txt (also holds the exploratory candidate-selection runs, whose script was temporary)
"""
import json, math, random, re, sys, types, time
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
nb_path, ckpt, key = sys.argv[1:4]
torch.set_num_threads(8); device = torch.device('cpu'); t0 = time.time()
src = [''.join(c['source']) for c in json.load(open(nb_path))['cells'] if c['cell_type'] == 'code']
fake = types.ModuleType('IPython.display'); fake.HTML = lambda s: s; fake.display = lambda x: None
sys.modules['IPython'] = types.ModuleType('IPython'); sys.modules['IPython.display'] = fake
exec("import os"); 
for s in src:
    if s.startswith(('#@title Helper 1', '#@title Helper 2')): exec(s)
cls = next(s for s in src if s.startswith('class CausalSelfAttention')); exec(cls)
for s in src:
    if '@torch.no_grad()\ndef sample_char' in s: exec(s)
    if 'def generate_over' in s: exec(s.split('# a bass the model')[0])
run = torch.load(ckpt, map_location='cpu', weights_only=True)
l2n = letter2number = {c: i for i, c in enumerate(run['vocab'])}; number2letter = dict(enumerate(run['vocab']))
encode = lambda s: [l2n[c] for c in s]; decode = lambda n: ''.join(number2letter[int(i)] for i in n)
model = MusicGPT(**run['config']).eval(); model.load_state_dict(run['checkpoints'][int(key) if key.isdigit() else key])
tunes = open(__import__('os').path.join(__import__('os').path.dirname(ckpt), 'baroque_abc.txt')).read().strip().split('\n\n')
exec(next(s for s in src if 'def group_of' in s).split("train_tunes = [t for t")[0].replace('DROP_FIGURES = False', 'DROP_FIGURES = False  # ') )
train_text = '\n\n'.join(t for t in tunes if group_of(t) not in val_groups)
val_tunes = [t for t in tunes if group_of(t) in val_groups]

# ---------------------------------------------------------------- (1) teacher forcing: bits per melody note
@torch.no_grad()
def char_lp(text):
    ids = torch.tensor(encode(text)); T = 512; out = np.full(len(ids), np.nan)
    starts = list(range(0, max(1, len(ids) - 1), 256))
    for b in range(0, len(starts), 8):
        x = torch.zeros(len(starts[b:b + 8]), T, dtype=torch.long)
        for r, s in enumerate(starts[b:b + 8]):
            w = ids[s:s + T]; x[r, :len(w)] = w
        lp = F.log_softmax(model(x), -1).numpy()
        for r, s in enumerate(starts[b:b + 8]):
            for p in range(max(1, s + (256 if s else 0) + 1) if s else 1, min(s + T, len(ids))):
                if np.isnan(out[p]) and p - s - 1 >= 0: out[p] = lp[r, p - s - 1, ids[p]]
    return out

def melody_regions(t):                           # (start, end) of the melody text of every bar
    b0 = t.index('\nK:') + 1; b0 = t.index('\n', b0) + 1
    return [(m.start(1), m.end(1)) for m in re.finditer(r'& ([^|&]*)\|', t) if m.start() >= b0]

def bits_per_note(t):
    lp = char_lp(t); bits = notes = 0
    for a, b in melody_regions(t):
        bits += -np.nansum(lp[a:b]) / math.log(2); notes += len(re.findall(r'[A-Ga-g]', t[a:b]))
    return bits, notes

def wrong_bass(t, rng):                          # bass bars shuffled among the inner full bars (melody unchanged)
    head = '\n'.join(t.split('\n')[:7]); body = t[len(head) + 1:]
    nl = body.split('|'); sides = [x.split('&') for x in nl]
    idx = [i for i in range(2, len(sides) - 2) if len(sides[i]) == 2 and sides[i][0].strip() and not sides[i][0].startswith('\n')]
    perm = idx[:]; rng.shuffle(perm)
    new = list(nl)
    for i, j in zip(idx, perm): new[i] = sides[j][0] + '&' + sides[i][1]
    return head + '\n' + '|'.join(new)

rng = random.Random(0); R = {}
for name, f in (('real bass + figures', lambda t: t), ('figures removed', lambda t: __import__('builtins') and strip_figures(t)), ('bass of other bars', lambda t: wrong_bass(t, rng))):
    bits = notes = 0
    for t in val_tunes:
        try: b, n = bits_per_note(f(t))
        except KeyError: continue
        bits += b; notes += n
    R[name] = bits / notes
    print(f'{name:22s} {bits / notes:.3f} bits per melody note ({notes} notes)', flush=True)
print(f"gain of real bass over wrong bass: {R['bass of other bars'] - R['real bass + figures']:.3f} bits/note; figures worth {R['figures removed'] - R['real bass + figures']:.3f}", flush=True)

# ---------------------------------------------------------------- (2) generation over real basses
def mel_stats(t, n=12):
    head, bars = read_bars(t); bars = [b for b in bars if b is not None][:n]
    durs, pit, leaps, same, rest, on = [], [], [], 0, 0, 0
    for bass, mel, e in bars:
        for d, p, tie, f in mel:
            if p is None: rest += 1; continue
            m = 12 * (p[2] + 1) + NAT[p[0]] + p[1]
            if pit: leaps.append(abs(m - pit[-1])); same += m == pit[-1]
            pit.append(m); durs.append(float(d))
    return dict(notes_per_bar=len(pit) / max(1, len(bars)), short_notes=100 * np.mean([d <= 0.25 for d in durs]) if durs else 0, rests=100 * rest / max(1, len(pit) + rest),
                leap=np.mean(leaps) if leaps else 0, big_leaps=100 * np.mean([l > 7 for l in leaps]) if leaps else 0, repeated=100 * same / max(1, len(leaps)),
                range=(max(pit) - min(pit)) if pit else 0)

tests = [t for t in val_tunes if '\nM:4/4\n' in t and 'Chorale' not in t and '(violin 1)' in t][:6] + [t for t in val_tunes if '\nM:4/4\n' in t and 'Chorale' in t][:4]
def real_first(t, n=12):
    b = [x.split('&')[0] for x in split_abc(t)[1].replace('\n', '').replace('|]', '|').split('|')[:n]]
    return header_of(t) + '|'.join(split_abc(t)[1].replace('\n', '').replace('|]', '|').split('|')[:n]) + '|]'
rows = {}
def lcs(sample):
    best, L = '', 8
    for i in range(0, len(sample) - 8):
        while i + L <= len(sample) and sample[i:i + L] in train_text: best = sample[i:i + L]; L += 1
    return len(best)
for T in (None, 0.5, 0.8, 1.0):
    S = []
    for i, t in enumerate(tests):
        if T is None: g = real_first(t)
        else: torch.manual_seed(100 + i); g = generate_over(bass_of(t), header_of(t), temperature=T)
        f = strong_fit(g); c = check_abc(g); ms = mel_stats(g); mel = '|'.join(x[1] for x in (b.split('&') for b in split_abc(g)[1].replace('\n', '').split('|')) if len(x) == 2)
        S.append(dict(fit=f[0], chance=f[1], bars_ok=100 * c['bar_ok'], errors=c['errors'], copy=lcs(mel), **ms))
    k = 'REAL' if T is None else f'T={T}'
    rows[k] = {m: float(np.nanmean([s[m] for s in S])) for m in S[0]}
    print(k, {m: round(v, 1) for m, v in rows[k].items()}, f'[{time.time() - t0:.0f} s]', flush=True)
