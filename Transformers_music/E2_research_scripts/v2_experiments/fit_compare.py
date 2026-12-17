"""How closely does the melody follow the chord symbols?  Shift the chords by k semitones:
real solos fit best at k=0 by a wide margin; a melody that ignores its chords fits about equally at every k."""
import sys, json, re, random, collections
import numpy as np
from abc_analyze import parse_notes, chord_info, metrics, ChordModel

def fit_by_shift(abc):
    head, notes = parse_notes(abc)
    ct = np.zeros(12); sc = np.zeros(12); w = 0; ctb = np.zeros(12); nb = 0
    for t, d, p, c in notes:
        if p is None: continue
        ci = chord_info(c)
        if not ci: continue
        dur = float(d)
        for k in range(12):
            rel = (p - ci[0] - k) % 12
            ct[k] += dur * (rel in ci[2]); sc[k] += dur * (rel in ci[3])
            if t % 2 == 0: ctb[k] += rel in ci[2]
        w += dur; nb += (t % 2 == 0)
    if not w: return None
    return ct / w, sc / w, ctb / max(nb, 1)

def summary(tunes, name):
    rows = [r for r in (fit_by_shift(t) for t in tunes) if r is not None]
    ct = np.mean([r[0] for r in rows], 0); sc = np.mean([r[1] for r in rows], 0); cb = np.mean([r[2] for r in rows], 0)
    best = np.mean([np.argmax(r[0]) == 0 for r in rows])
    print(f'{name:28s} chordtone(dur) {ct[0]:.3f}  others {ct[1:].mean():.3f}  contrast {ct[0]-ct[1:].mean():+.3f}  '
          f'beat-ct {cb[0]:.3f} (others {cb[1:].mean():.3f})  scale {sc[0]:.3f} (others {sc[1:].mean():.3f})  k=0 best {best:.0%}')

if __name__ == '__main__':
    for f in sys.argv[1:]:
        if f.endswith('.json'):
            summary(json.load(open(f))['gens'], f)
        else:
            tunes = open(f).read().strip().split('\n\n')
            summary(random.Random(0).sample(tunes, min(400, len(tunes))), f)
