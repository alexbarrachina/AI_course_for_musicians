"""One line per generation set: chord tracking + phrasing.  usage: python score.py gens.json ..."""
import sys, json, random
import numpy as np, pandas as pd
from fit_compare import fit_by_shift
from abc_analyze import metrics, ChordModel
from evalq import train_tunes, val_tunes, CM

def score(tunes):
    rows = [r for r in (fit_by_shift(t) for t in tunes) if r is not None]
    ct = np.mean([r[0] for r in rows], 0)
    m = pd.DataFrame([metrics(t, CM) for t in tunes]).mean(numeric_only=True)
    return dict(ct0=ct[0], ct_fourth=max(ct[5], ct[7]), contrast=ct[0] - ct[1:].mean(),
                rest=m.rest_frac, phrase=m.phrase_len, bar_ok=m.bar_ok, finished=m.finished,
                chg_bar=m.changes_per_bar, chord_logp=m.chord_logp, n=len(tunes))

if __name__ == '__main__':
    out = {'real (val)': score(val_tunes)}
    for f in sys.argv[1:]:
        out[f] = score(json.load(open(f))['gens'])
    print(pd.DataFrame(out).T.round(3).to_string())
