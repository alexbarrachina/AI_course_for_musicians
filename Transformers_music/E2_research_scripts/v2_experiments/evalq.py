"""Compare generated choruses with real validation choruses on musical statistics.
usage: python evalq.py RUN.pt[:step] [N=40] [T=0.8] [top_k=0] [top_p=1] [device=cpu] [out=file.json]"""
import sys, json, re, random, math
import numpy as np, pandas as pd
import torch, torch.nn as nn, torch.nn.functional as F
from abc_analyze import metrics, ChordModel

NB = '/Volumes/DADES/Deep/IA_course/Transformers_music/E2_music_GPT_jazz.ipynb'
nb = json.load(open(NB))
exec('\n'.join(''.join(c['source']) for c in nb['cells']
               if c['cell_type'] == 'code' and 'class MusicGPT' in ''.join(c['source'])))


def solo_of(t):
    return re.search(r'^T:(.*)$', t, re.M).group(1) + ' / ' + re.search(r'^C:(.*)$', t, re.M).group(1)


orig = open('../nbfull/E2_files/jazz_abc.txt').read().strip().split('\n\n')
solos = sorted(set(solo_of(t) for t in orig))
random.Random(42).shuffle(solos)
val_solos = set(solos[:len(solos) // 10])
train_tunes = [t for t in orig if solo_of(t) not in val_solos]
val_tunes = [t for t in orig if solo_of(t) in val_solos]
CM = ChordModel(train_tunes)


def header(t):
    lines = t.split('\n')
    i = next(i for i, l in enumerate(lines) if l.startswith('K:'))
    return '\n'.join(lines[:i + 1]) + '\n'


@torch.no_grad()
def generate(model, prompt, chars, device, n=1500, temperature=0.8, top_k=0, top_p=1.0):
    l2n = {c: i for i, c in enumerate(chars)}
    model.eval()
    idx = torch.tensor([[l2n[c] for c in prompt]], device=device)
    out = prompt
    for _ in range(n):
        logits = model(idx[:, -model.block_size:])[0, -1] / temperature
        if top_k:
            logits[logits < torch.topk(logits, top_k).values[-1]] = -float('inf')
        probs = F.softmax(logits, -1)
        if top_p < 1:
            sp, si = torch.sort(probs, descending=True)
            cut = torch.cumsum(sp, 0) - sp > top_p
            sp[cut] = 0
            probs = torch.zeros_like(probs).scatter(0, si, sp)
        nxt = torch.multinomial(probs, 1)
        idx = torch.cat([idx, nxt.view(1, 1)], 1)
        out += chars[nxt.item()]
        if out.endswith('|]') or out.endswith('\n\n'):
            break
        if out.endswith('\nX:'):
            out = out[:-3]
            break
    return out


def summarize(rows):
    return pd.DataFrame(rows).mean(numeric_only=True)


def reference(N=None):
    return summarize([metrics(t, CM) for t in (val_tunes if N is None else val_tunes[:N])])


if __name__ == '__main__':
    path = sys.argv[1]
    step = None
    if ':' in path:
        path, step = path.split(':')
        step = int(step)
    kw = dict(a.split('=') for a in sys.argv[2:])
    N, T = int(kw.get('N', 40)), float(kw.get('T', 0.8))
    top_k, top_p = int(kw.get('top_k', 0)), float(kw.get('top_p', 1))
    device = torch.device(kw.get('device', 'cpu'))
    run = torch.load(path, map_location='cpu', weights_only=False)
    model = MusicGPT(**run['config']).to(device)
    ck = run['checkpoints']
    model.load_state_dict(ck[step or max(ck)])
    picks = random.Random(0).sample(val_tunes, N)
    torch.manual_seed(0)
    CLASS = 'X:1\nT:Blues for E2\nC:Charlie Parker (as)\nR:bebop, swing\nM:4/4\nL:1/8\nQ:1/4=200\nK:Bb\n'
    prompts = [CLASS] * N if kw.get('prompt') == 'class' else [header(t) for t in picks]
    gens = [generate(model, p, run['vocab'], device, temperature=T, top_k=top_k, top_p=top_p) for p in prompts]
    g = summarize([metrics(x, CM) for x in gens])
    r = summarize([metrics(t, CM) for t in val_tunes])
    df = pd.DataFrame(dict(real=r, generated=g))
    print(path, step or max(ck), kw)
    print(df.round(3).to_string())
    if 'out' in kw:
        json.dump(dict(gens=gens, kw=kw, summary=g.to_dict()), open(kw['out'], 'w'))
