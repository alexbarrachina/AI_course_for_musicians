"""chord gain (bits per note) grouped by the root of the current chord, plus how often each root occurs
in the 1-key training data."""
import sys, re, collections
import numpy as np
from chord_swap import evaluate, val_choruses, move_chords, TOK, pc, STD, XC

def roots_per_note(abc):
    i = abc.index('\nK:'); i = abc.index('\n', i + 1) + 1
    out, root = [], None
    for m in TOK.finditer(abc, i):
        if m.group('chord'):
            mm = re.match(r'"([A-G][#b]?)', m.group('chord'))
            root = pc(mm.group(1)) if mm else None
        elif m.group('pitch'):
            out.append(root)
    return out

FLAT = ['C', 'Db', 'D', 'Eb', 'E', 'F', 'Gb', 'G', 'Ab', 'A', 'Bb', 'B']
train = open(STD).read().strip().split('\n\n')
freq = collections.Counter(r for t in train for r in roots_per_note(t) if r is not None)
tot = sum(freq.values())
order = [r for r, _ in freq.most_common()]
print('root      ' + ' '.join('%6s' % FLAT[r] for r in order))
print('share     ' + ' '.join('%5.1f%%' % (100 * freq[r] / tot) for r in order))
for a in sys.argv[1:]:
    fmt, step, per_k = evaluate(a)
    val = [t for t in val_choruses(XC if fmt == 'xc' else STD)]
    gains = collections.defaultdict(list)
    for i, t in enumerate(val):
        roots = roots_per_note(move_chords(t, 0))
        g = np.mean([per_k[k][i][0] - per_k[0][i][0] for k in per_k if k], 0)
        for r, x in zip(roots, g):
            if r is not None:
                gains[r].append(x)
    top = order[:4]; rare = order[6:]
    print('%-10s' % a.split('/')[-1][4:14] + ' '.join('%6.3f' % np.mean(gains[r]) for r in order),
          '| top-4 roots %.3f  rarest-6 %.3f' % (np.mean(np.concatenate([gains[r] for r in top])), np.mean(np.concatenate([gains[r] for r in rare]))))
