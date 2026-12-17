"""Two checks on the chord gain of chord_swap.py:
1. transposed: the same validation solos moved to another key (from the 12-key files). A model that learned
   'this chord -> these notes' in general keeps its chord gain; one that learned it only in the keys it saw loses it.
2. known tunes: validation choruses whose tune (T:) is also played by another soloist in the training data."""
import sys, re, random
import numpy as np
from chord_swap import evaluate, val_choruses, solo_of, STD, XC, DEV, pc

def tonic(t):
    return pc(re.search(r'^K:([A-G][#b]?)', t, re.M).group(1))

def transposed(orig_file, file12, n_seed=0):
    orig = val_choruses(orig_file)
    key0 = {solo_of(t): tonic(t) for t in orig}
    recs = [t for t in open(file12).read().strip().split('\n\n') if solo_of(t) in key0 and tonic(t) != key0[solo_of(t)]]
    return random.Random(n_seed).sample(recs, len(orig))

def gain(per_k, idx=None):
    others = [k for k in per_k if k]
    idx = range(len(per_k[0])) if idx is None else idx
    return np.mean(np.concatenate([np.mean([per_k[k][i][0] - per_k[0][i][0] for k in others], 0) for i in idx]))

train_titles = {}
for f in (STD,):
    tunes = open(f).read().strip().split('\n\n')
    val_s = {solo_of(t) for t in val_choruses(f)}
    train_titles = {re.search(r'^T:(.*)$', t, re.M).group(1) for t in tunes if solo_of(t) not in val_s}

for path, fmt in [('run_base.pt', 'std'), ('run_k12_256.pt', 'std'), ('run_xc1_256.pt', 'xc'), ('run_xc12_256.pt', 'xc')]:
    f1, f12 = (XC, DEV + '/jazz_abc_xcf12.txt') if fmt == 'xc' else (STD, DEV + '/jazz_abc_k12.txt')
    val = val_choruses(f1)
    _, _, pk = evaluate(DEV + '/' + path, texts=val)
    _, _, pt = evaluate(DEV + '/' + path, texts=transposed(f1, f12))
    known = [i for i, t in enumerate(val) if re.search(r'^T:(.*)$', t, re.M).group(1) in train_titles]
    new = [i for i in range(len(val)) if i not in set(known)]
    print(f'{path:16s} original keys {gain(pk):.3f}  other keys {gain(pt):.3f}  |  known tunes {gain(pk, known):.3f} '
          f'({len(known)} ch.)  new tunes {gain(pk, new):.3f} ({len(new)} ch.)', flush=True)
