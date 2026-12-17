"""
Question: does the E3 model obey the number of notes (~n), and if not, why?
Claim: the obtained number follows the asked one. Supported if correlation >= 0.8 and slope >= 0.8; refuted if correlation < 0.3; between = weak.
Data: validation tunes of the notebook (never trained on). Corelli violin 1, 4/4; the real music before the bar is the context.
Method: at real bars 4-7, keep the real bass, ask for 1, 2, 4, 6, 8, 12 or 16 notes and sample 8 versions of that one bar (T 0.8).
  Teacher forcing: bits of the REAL melody bar with its true number, and with a wrong one (another bar's number).
Reference: the true number of the bar, and the number of notes in the bar before (does the model copy the rhythm it just read?).
Run: python e3_control_eval.py NOTEBOOK E3_CHECKPOINT DATA KEY [n_bars] [val|train]     Results: printed; saved by hand in e3_control_eval__<date>.txt
"""
import json, math, os, random, re, sys, time, types
import numpy as np, pandas as pd, torch, torch.nn as nn, torch.nn.functional as F
nb_path, ckpt, data, key = sys.argv[1:5]; NB = int(sys.argv[5]) if len(sys.argv) > 5 else 20
K, REQ = 8, [1, 2, 4, 6, 8, 12, 16]
f_ = types.ModuleType('IPython.display'); f_.HTML = f_.display = lambda x: None
sys.modules['IPython'] = types.ModuleType('IPython'); sys.modules['IPython.display'] = f_
device = torch.device('mps' if torch.backends.mps.is_available() else 'cpu')
src = [''.join(c['source']) for c in json.load(open(nb_path))['cells'] if c['cell_type'] == 'code']
for s in src:
    if s.startswith('#@title Helper'): exec(s)
tunes = open(data).read().strip().split('\n\n')
g = next(s for s in src if 'def group_of' in s); exec(g[:g.index('N_KEYS')])
c = next(s for s in src if 'def add_control' in s); exec(c[:c.index('train_control')])
SPLIT = sys.argv[6] if len(sys.argv) > 6 else 'val'     # 'train': tunes it was trained on (teacher forcing only)
val = [t for t in tunes if (group_of(t) in val_groups) == (SPLIT == 'val')]
run = torch.load(ckpt, map_location='cpu', weights_only=True)
number2letter = dict(enumerate(run['vocab'])); letter2number = {l: i for i, l in number2letter.items()}
model = MusicGPT(**run['config']); model.load_state_dict(run['checkpoints'][int(key) if key.isdigit() else key]); model.to(device).eval()
t0 = time.time()

# ------------------------------------------------ bars: (text before the number, true n, n of the bar before, real melody, bass, kind, header)
bars = []
for t in [t for t in val if '\nM:4/4\n' in t and 'Chorale' not in t and '(violin 1)' in t]:
    x = add_control(t); cnt = note_counts(t); pos = [m.start() for m in re.finditer('~', x)]
    full = [b for b in read_bars(t)[1]]
    for i in range(3, min(7, len(pos) - 1)):
        mel = re.match(r'~\d+ ([^|]*)\|', x[pos[i]:])
        if mel is None or full[i] is None or length(full[i][0]) != 4: continue
        bass = x[:pos[i]].rsplit('|', 1)[-1].split('&')[0].strip()
        bars.append((x[:pos[i]], cnt[i], cnt[i - 1], mel.group(1), bass, split_abc(t)[0]['R'], header_of(t)))
random.Random(0).shuffle(bars); bars = bars[:NB]
print(f'checkpoint {key}; {len(bars)} bars; true numbers {sorted(b[1] for b in bars)}')

# ------------------------------------------------ teacher forcing
@torch.no_grad()
def melody_bits(before, n, mel):
    s = encode(before + f'~{n} ' + mel + '|')[-512:]; L = len(mel) + 1
    lp = F.log_softmax(model(torch.tensor([s], device=device))[0].float(), -1).cpu()
    return -sum(float(lp[len(s) - L - 1 + j, s[len(s) - L + j]]) for j in range(L)) / math.log(2)
rng = random.Random(1); d, dfar = [], []
for before, n, prev, mel, *_ in bars:
    a = melody_bits(before, n, mel)
    others = [m for m in (1, 2, 3, 4, 5, 6, 8, 10, 12) if m != n]
    w = [melody_bits(before, m, mel) for m in others]
    d.append(np.mean(w) - a); dfar.append((a, min(w), others[int(np.argmin(w))], n))
print(f'teacher forcing: the true number saves {np.mean(d):.2f} bits per bar of melody (bar costs {np.mean([x[0] for x in dfar]):.1f} bits); '
      f'the true number is the best of 10 in {100 * np.mean([x[0] <= x[1] for x in dfar]):.0f}% of bars')
# what number would the model itself write? (how well can it be guessed from the context: is the number redundant?)
@torch.no_grad()
def guess(before):
    cand = list(range(0, 17)); out = []
    for m in cand:
        s = encode(before + f'~{m} ')[-512:]; L = len(str(m)) + 1
        lp = F.log_softmax(model(torch.tensor([s], device=device))[0].float(), -1).cpu()
        out.append(sum(float(lp[len(s) - L - 1 + j, s[len(s) - L + j]]) for j in range(L)))
    p = np.exp(out); return p / p.sum()
P = [guess(b[0]) for b in bars]
print(f'the model guesses the true number exactly (top choice) in {100 * np.mean([int(np.argmax(p)) == b[1] for p, b in zip(P, bars)]):.0f}% of bars; '
      f'the number costs {np.mean([-math.log2(max(p[b[1]], 1e-9)) for p, b in zip(P, bars)]):.1f} bits')

if SPLIT == 'train': sys.exit()
# ------------------------------------------------ sampling one bar
@torch.no_grad()
def sample(prompts, T=0.8, max_chars=60):
    ids = [encode(p)[-440:] for p in prompts]; out = [''] * len(ids); done = [None] * len(ids)
    for _ in range(max_chars):
        n = max(map(len, ids)); pad = -(-n // 128) * 128
        x = torch.zeros(len(ids), min(512, pad), dtype=torch.long)
        for r, s in enumerate(ids): x[r, :len(s)] = torch.tensor(s)
        lg = model(x.to(device))[torch.arange(len(ids)), torch.tensor([len(s) - 1 for s in ids])].float().cpu() / T
        new = torch.multinomial(F.softmax(lg, -1), 1)[:, 0].tolist()
        for r, k in enumerate(new):
            if done[r] is not None: continue
            ch = number2letter[k]
            if ch == '|': done[r] = True
            elif ch in '\n&': done[r] = False
            else: out[r] += ch; ids[r].append(k)
        if None not in done: break
    return [o if dn else None for o, dn in zip(out, done)]

rows = []
for bi, (before, n, prev, mel, bass, kind, head) in enumerate(bars):
    reqs = REQ + ['true']
    prompts = [before + f'~{n if q == "true" else q} ' for q in reqs for _ in range(K)]
    torch.manual_seed(bi); got = sample(prompts)
    for j, m in enumerate(got):
        q = reqs[j // K]; asked = n if q == 'true' else q
        ok = right_length(bass, m, split_abc(head)[0]['K'])
        cnt = note_counts(before + '~0 ' + m + '|')[-1] if m is not None else np.nan
        rows.append(dict(bar=bi, req=str(q), asked=asked, got=cnt, ok=ok, prev=prev, true=n, kind=kind, fit=fit_score(bass, m, head) if ok else np.nan))
df = pd.DataFrame(rows); v = df.dropna(subset=['got'])
def line(x):
    e = (x.got - x.asked).abs()
    return pd.Series(dict(asked=x.asked.mean(), got=x.got.mean(), sd=x.got.std(), exact=100 * (e == 0).mean(), near=100 * (e <= 1).mean(), right_len=100 * x.ok.mean(), fit=x.fit.mean()))
tab = v.groupby('req').apply(line); tab = tab.loc[[str(r) for r in REQ] + ['true']]
print(tab.round(1))
fx = v[v.req != 'true']; r = np.corrcoef(fx.asked, fx.got)[0, 1]
X = np.column_stack([np.ones(len(fx)), fx.asked, fx.prev]); beta = np.linalg.lstsq(X, fx.got, rcond=None)[0]
slope = np.polyfit(fx.asked, fx.got, 1)[0]
bs = [np.corrcoef(s.asked, s.got)[0, 1] for s in (pd.concat([fx[fx.bar == b] for b in np.random.RandomState(i).choice(fx.bar.unique(), fx.bar.nunique())]) for i in range(300))]
print(f'correlation asked/obtained {r:.2f} (95% {np.percentile(bs, 2.5):.2f} to {np.percentile(bs, 97.5):.2f}); slope {slope:.2f} (1 = obeys)')
print(f'obtained = {beta[0]:.1f} + {beta[1]:.2f} x asked + {beta[2]:.2f} x notes of the bar before')
lo = fx[fx.asked <= 8]; print(f'asked 1-8 only: correlation {np.corrcoef(lo.asked, lo.got)[0, 1]:.2f}, slope {np.polyfit(lo.asked, lo.got, 1)[0]:.2f}')
# candidate selection on these same 8 samples: right length, then closest number
best = []
for (b, q), x in df[df.req != 'true'].groupby(['bar', 'req']):
    y = x[x.ok & x.got.notna()]
    if len(y): z = y.iloc[(y.got - y.asked).abs().argmin()]; best.append((z.asked, z.got))
best = pd.DataFrame(best, columns=['asked', 'got'])
print('best of 8 (right length, closest number):', {int(a): (round(x.got.mean(), 1), f'{100 * (x.got - x.asked).abs().le(1).mean():.0f}% within 1') for a, x in best.groupby('asked')}, f'correlation {best.corr().iloc[0, 1]:.2f}')
print(f'[{time.time() - t0:.0f} s]')
