"""Musical statistics of one jazz-ABC chorus: chord tones, phrasing, intervals, harmony."""
import re, math, collections
from fractions import Fraction as Fr
import numpy as np
from abc_check import check_abc, split_header

LETTERS = 'CDEFGAB'
NAT_PC = dict(C=0, D=2, E=4, F=5, G=7, A=9, B=11)
SHARPS, FLATS = 'FCGDAEB', 'BEADGCF'
MAJ_FIFTHS = {'C': 0, 'G': 1, 'D': 2, 'A': 3, 'E': 4, 'B': 5, 'F#': 6, 'C#': 7,
              'F': -1, 'Bb': -2, 'Eb': -3, 'Ab': -4, 'Db': -5, 'Gb': -6, 'Cb': -7}
PCN = {0: 'C', 1: 'Db', 2: 'D', 3: 'Eb', 4: 'E', 5: 'F', 6: 'Gb', 7: 'G', 8: 'Ab', 9: 'A', 10: 'Bb', 11: 'B'}


def pc_of(n):
    return (NAT_PC[n[0]] + sum({'#': 1, 'b': -1}[a] for a in n[1:])) % 12


def key_sig(k):
    m = re.match(r'([A-G][#b]?)(mix|maj|min|dor|m)?', k or 'C')
    if not m:
        return {l: 0 for l in LETTERS}
    t, mode = m.group(1), m.group(2) or ''
    pc = pc_of(t)
    rel = {'m': 3, 'min': 3, 'dor': -2, 'mix': 5}.get(mode, 0)
    f = MAJ_FIFTHS.get(PCN[(pc + rel) % 12], 0)
    sig = {l: 0 for l in LETTERS}
    for l in (SHARPS[:f] if f > 0 else FLATS[:-f]):
        sig[l] = 1 if f > 0 else -1
    return sig


TOK = re.compile(r"""
    (?P<chord>"[^"\n]*")
  | (?P<tuplet>\((?P<p>[2-9])(?::(?P<q>\d*))?(?::(?P<r>\d*))?)
  | (?P<note>(?P<acc>\^\^|__|[_=^])?(?P<letter>[A-Ga-gz])(?P<oct>[,']*)(?P<num>\d*)(?P<slash>/*)(?P<den>\d*))
  | (?P<bar>\|\]|\|)
  | (?P<tie>-)
  | (?P<space>\s+)
""", re.X)


def parse_notes(abc):
    """-> list of [t, dur, midi|None, chord|None] (t, dur in 8ths), ties merged."""
    head, body = split_header(abc)
    sig = key_sig(head.get('K', 'C'))
    state, notes, t, chord, tie = {}, [], Fr(0), None, False
    tup_left, tup_f = 0, Fr(1)
    pos = 0
    while pos < len(body):
        m = TOK.match(body, pos)
        if not m:
            pos += 1
            continue
        pos = m.end()
        if m.group('chord'):
            chord = m.group('chord')[1:-1]
        elif m.group('tuplet'):
            p = int(m.group('p'))
            q = int(m.group('q')) if m.group('q') else (3 if p in (2, 4, 8) else 2)
            r = int(m.group('r')) if m.group('r') else p
            tup_left, tup_f = r, Fr(q, p)
        elif m.group('note'):
            d = Fr(int(m.group('num'))) if m.group('num') else Fr(1)
            if m.group('slash'):
                d /= int(m.group('den')) if m.group('den') else 2 ** len(m.group('slash'))
            if tup_left:
                d *= tup_f
                tup_left -= 1
            L = m.group('letter')
            if L == 'z':
                notes.append([t, d, None, chord])
                tie = False
            else:
                up = L.upper()
                octv = 4 if L.isupper() else 5
                octv += m.group('oct').count("'") - m.group('oct').count(',')
                key = (up, octv)
                if m.group('acc'):
                    state[key] = {'^': 1, '_': -1, '=': 0, '^^': 2, '__': -2}[m.group('acc')]
                acc = state.get(key, sig[up])
                midi = 12 * (octv + 1) + NAT_PC[up] + acc
                if tie and notes and notes[-1][2] == midi:
                    notes[-1][1] += d
                else:
                    notes.append([t, d, midi, chord])
                tie = False
            t += d
        elif m.group('tie'):
            tie = True
        elif m.group('bar'):
            state = {}
    return head, notes


# ------------------------------------------------------------------ chords
def chord_info(c):
    """lead-sheet chord -> (root pc, quality class, chord tones, scale tones) or None."""
    m = re.match(r'([A-G][#b]?)([^/]*)', c or '')
    if not m:
        return None
    root, q = pc_of(m.group(1)), m.group(2)
    if q.startswith('m7b5'):
        cls, ct, sc = 'hdim', {0, 3, 6, 10}, {0, 2, 3, 5, 6, 8, 10}
    elif q.startswith('dim'):
        cls, ct, sc = 'dim', {0, 3, 6, 9}, {0, 2, 3, 5, 6, 8, 9, 11}
    elif q.startswith('m') and not q.startswith('maj'):
        cls = 'min'
        ct = {0, 3, 7, 11} if 'maj' in q else {0, 3, 7, 9} if q[1:2] == '6' else {0, 3, 7, 10}
        sc = {0, 2, 3, 5, 7, 9, 10, 11}
    elif 'sus' in q:
        cls, ct, sc = 'sus', {0, 5, 7, 10}, {0, 2, 4, 5, 7, 9, 10}
    elif q.startswith('aug') or '#5' in q:
        cls, ct, sc = 'aug', {0, 4, 8, 10}, {0, 2, 4, 6, 8, 10}
    elif q.startswith('maj') or q.startswith('6') or q in ('', 'add9'):
        cls = 'maj'
        ct = {0, 4, 7, 11} if q.startswith('maj') else {0, 4, 7, 9} if q.startswith('6') else {0, 4, 7}
        sc = {0, 2, 4, 5, 6, 7, 9, 11}
    elif q[:1] in ('7', '9', '1'):
        cls, ct = 'dom', {0, 4, 7, 10}
        sc = {0, 2, 3, 4, 5, 7, 9, 10}                  # mixolydian + blue 3rd (#9)
        if 'alt' in q:
            sc = {0, 1, 3, 4, 6, 8, 10}
        for t, iv in (('b9', 1), ('#9', 3), ('#11', 6), ('b13', 8), ('b5', 6)):
            if t in q:
                sc.add(iv)
    else:
        return None
    return root, cls, ct, sc


def chord_seq(abc):
    out = []
    for c in re.findall(r'"([^"\n]*)"', split_header(abc)[1]):
        ci = chord_info(c)
        if ci and (not out or out[-1][:2] != ci[:2]):
            out.append(ci[:2])
    return out


def chord_bigrams(seq):
    return [((b[0] - a[0]) % 12, a[1], b[1]) for a, b in zip(seq, seq[1:])]


class ChordModel:
    """Transposition-invariant chord bigram model (root motion + quality) from real data."""
    def __init__(self, tunes):
        self.c = collections.Counter(bg for t in tunes for bg in chord_bigrams(chord_seq(t)))
        self.ctx = collections.Counter()
        for (iv, a, b), n in self.c.items():
            self.ctx[a] += n
        self.V = 12 * 7

    def logp(self, tune):
        bg = chord_bigrams(chord_seq(tune))
        if not bg:
            return float('nan')
        return float(np.mean([math.log((self.c[x] + 1) / (self.ctx[x[1]] + self.V)) for x in bg]))


# ------------------------------------------------------------------ metrics
def metrics(abc, chord_model=None):
    chk = check_abc(abc)
    head, notes = parse_notes(abc)
    total = sum(n[1] for n in notes) or Fr(1)
    pitched = [n for n in notes if n[2] is not None]
    ct = sc = cnt = ctb = cntb = 0
    for t, d, p, c in pitched:
        ci = chord_info(c)
        if not ci:
            continue
        rel = (p - ci[0]) % 12
        cnt += 1
        ct += rel in ci[2]
        sc += rel in ci[3]
        if t % 2 == 0:
            cntb += 1
            ctb += rel in ci[2]
    # phrases: separated by rests of a quarter or more
    phrases, cur = [], []
    for t, d, p, c in notes:
        if p is None and d >= 2:
            if cur:
                phrases.append(cur)
            cur = []
        elif p is not None:
            cur.append(p)
    if cur:
        phrases.append(cur)
    ivs = [abs(b - a) for ph in phrases for a, b in zip(ph, ph[1:])]
    durs = collections.Counter(n[1] for n in pitched)
    out = dict(
        bar_ok=chk['bar_ok'], n_bars=chk['n_bars'], finished=chk['finished'],
        notes_per_bar=len(pitched) / max(chk['n_bars'], 1),
        chord_tone=ct / cnt if cnt else np.nan, chord_tone_beat=ctb / cntb if cntb else np.nan,
        scale_tone=sc / cnt if cnt else np.nan,
        rest_frac=float(sum(n[1] for n in notes if n[2] is None) / total),
        phrase_len=float(np.mean([len(p) for p in phrases])) if phrases else np.nan,
        abs_interval=float(np.mean(ivs)) if ivs else np.nan,
        leap_frac=float(np.mean([i > 7 for i in ivs])) if ivs else np.nan,
        step_frac=float(np.mean([0 < i <= 2 for i in ivs])) if ivs else np.nan,
        repeat_frac=float(np.mean([i == 0 for i in ivs])) if ivs else np.nan,
        pitch_range=(max(n[2] for n in pitched) - min(n[2] for n in pitched)) if pitched else np.nan,
        triplet_frac=abc.count('(3') / max(len(pitched), 1),
        chords_per_bar=len(chk['chords']) / max(chk['n_bars'], 1),
        changes_per_bar=sum(1 for a, b in zip([None] + chk['chords'], chk['chords']) if a != b) / max(chk['n_bars'], 1),
    )
    if chord_model:
        out['chord_logp'] = chord_model.logp(abc)
    return out
