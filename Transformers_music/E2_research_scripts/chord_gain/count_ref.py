"""Reference: how much do the chords tell about the next note, for a simple counting model that
knows pitch arithmetic (everything is measured in semitones above the key's tonic, so 1 key and 12 keys
are the same data for it)?  Context: the key, the last two notes, and (or not) the current chord.
Scored like chord_swap.py: bits per note on the validation solos, real chords vs chords moved by k."""
import sys, re, random, collections, math
import numpy as np
sys.path.insert(0, '/private/tmp/claude-501/-Users-alexbarrachina--claude-spares-spare-B45n9H/47ccb2db-4f32-486c-b1f4-50ea80308cc3/scratchpad/dev')
from abc_analyze import parse_notes, chord_info, pc_of
from chord_swap import STD, solo_of

tunes = open(STD).read().strip().split('\n\n')
solos = sorted(set(solo_of(t) for t in tunes)); random.Random(42).shuffle(solos)
val_s = set(solos[:len(solos) // 10])

def events(t):
    head, notes = parse_notes(t)
    k = re.match(r'([A-G][#b]?)', head.get('K', 'C')).group(1)
    tonic = pc_of(k)
    out, prev = [], (None, None)
    for _, _, p, c in notes:
        if p is None:
            continue
        ci = chord_info(c)
        chord = ((ci[0] - tonic) % 12, ci[1]) if ci else None
        y = (p - tonic) % 12
        out.append((y, prev[0], prev[1], chord))
        prev = (y, prev[0])
    return out

train = [e for t in tunes if solo_of(t) not in val_s for e in events(t)]
val = [e for t in tunes if solo_of(t) in val_s for e in events(t)]
BETA = 8.0
levels_chord = [lambda y, a, b, c: (a, b, c), lambda y, a, b, c: (a, c), lambda y, a, b, c: (a,), lambda y, a, b, c: ()]
levels_plain = [lambda y, a, b, c: (a, b), lambda y, a, b, c: (a,), lambda y, a, b, c: ()]

def fit(levels):
    tabs = [collections.defaultdict(collections.Counter) for _ in levels]
    for y, a, b, c in train:
        for tab, f in zip(tabs, levels):
            tab[f(y, a, b, c)][y] += 1
    def prob(y, a, b, c):
        p = 1 / 12
        for tab, f in reversed(list(zip(tabs, levels))):
            cnt = tab.get(f(y, a, b, c))
            if cnt:
                n = sum(cnt.values())
                p = (cnt[y] + BETA * p) / (n + BETA)
        return p
    return prob

pc_chord, pc_plain = fit(levels_chord), fit(levels_plain)
bits = lambda prob, ev: -np.mean([math.log2(prob(*e)) for e in ev])
moved = lambda ev, k: [(y, a, b, ((c[0] + k) % 12, c[1]) if c else None) for y, a, b, c in ev]
b_plain = bits(pc_plain, val)
b_real = bits(pc_chord, val)
b_moved = {k: bits(pc_chord, moved(val, k)) for k in range(1, 12)}
print(f'{len(train)} train notes, {len(val)} validation notes; pitch class only (12 choices, uniform = 3.58 bits)')
print(f'no chords: {b_plain:.3f} bits/note   real chords: {b_real:.3f}   -> the chords are worth {b_plain - b_real:.3f} bits/note')
print('chords moved by k: ' + ' '.join(f'{k}:{b_moved[k] - b_real:+.3f}' for k in range(1, 12)))
print(f'chord gain (mean over k) {np.mean([b_moved[k] - b_real for k in b_moved]):.3f}   by a fourth {np.mean([b_moved[5] - b_real, b_moved[7] - b_real]):.3f}')
