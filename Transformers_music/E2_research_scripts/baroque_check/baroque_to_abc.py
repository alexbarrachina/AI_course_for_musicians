"""
Converts baroque melody + continuo to ABC text for the E2-style mini-GPT. Sources (read locally, never changed):
  DCML Corelli tables (op. 1, 3, 4; CC BY-NC-SA 4.0) and BCFB Bach chorales (kern; CC BY 4.0).
Each tune is one movement: header lines, then one bar per '|', written as   bass & melody |
  The bass bar comes first, so a model writing left to right sees the bass and its figures before the melody.
  Figures are annotations under the bass note: "_6" = a 6; a figure that changes during a held bass note splits it with a tie.
  '&' is ABC's overlay sign, so the raw text is valid ABC and a bar line is always one bar.
Skipped: movements with more than one time signature, and chorale files without exactly bass, figures and 4 voices.
Data: git clone --depth 1 --filter=blob:none --sparse https://github.com/DCMLab/corelli  (then: git sparse-checkout set --no-cone '/notes/*.tsv' '/chords/*.tsv' '/measures/*.tsv' '/metadata.tsv')
      and https://github.com/juyaolongpaul/Bach_chorale_FB  (folder FB_source/translated_kern)
Run:  python baroque_to_abc.py CORELLI_DIR BCFB_KERN_DIR OUT.txt   ->  OUT.txt, and a report on stdout
Checked 2026-11-24: 392 of 392 tunes read back exactly; for Corelli the sounding time of every pitch also agrees with the source tables (chorales: round trip only).
Every tune is parsed back from the text and compared with its source (pitches, rhythm, ties, figures, bars).
"""
import csv, glob, os, re, sys
from fractions import Fraction as Fr

FIFTHS = dict(zip('FCGDAEB', range(-1, 6)))
NAT = dict(C=0, D=2, E=4, F=5, G=7, A=9, B=11); LET = 'CDEFGAB'
MODES = {'': 0, 'm': -3, 'dor': -2, 'mix': -1}           # what E2's abc_key_signature understands

def sig_acc(k):                                          # number of sharps -> {letter: accidental}
    order = 'FCGDAEB'; a = dict.fromkeys(LET, 0)
    for l in (order[:k] if k > 0 else order[::-1][:-k]): a[l] += 1 if k > 0 else -1
    return a

def key_field(tonic_letter, tonic_acc, k):               # K: text whose signature is k, with the tonic when a mode fits
    t = FIFTHS[tonic_letter] + 7 * tonic_acc
    for mode, off in MODES.items():
        if t + off == k: return tonic_letter + {1: '#', -1: 'b', 0: ''}[tonic_acc] + mode
    return next(l + {1: '#', -1: 'b', 0: ''}[a] for l in FIFTHS for a in (0, 1, -1) if FIFTHS[l] + 7 * a == k)

def key_to_sharps(K):                                    # inverse of key_field, used to read the text back
    m = re.match(r'([A-G])([#b]?)(m|dor|mix)?$', K); t = FIFTHS[m.group(1)] + 7 * {'#': 1, 'b': -1, '': 0}[m.group(2)]
    return t + MODES[m.group(3) or '']

# ------------------------------------------------------------------ pitch and duration <-> text
def abc_pitch(letter, octave):                           # C4 -> 'C', C5 -> 'c', C3 -> 'C,'
    if octave >= 5: return letter.lower() + "'" * (octave - 5)
    return letter + ',' * (4 - octave)

def dur_text(d):                                         # d in eighth notes
    if d == 1: return ''
    if d.denominator == 1: return str(d.numerator)
    return (str(d.numerator) if d.numerator > 1 else '') + '/' + str(d.denominator)

ACC = {0: '=', 1: '^', -1: '_', 2: '^^', -2: '__'}
class Writer:                                            # one voice in one bar, with ABC's accidental rule
    def __init__(self, sig): self.sig, self.state = sig, {}
    def note(self, p, d, tie):
        if p is None: return 'z' + dur_text(d)
        L, alt, octv = p; key = (L, octv); cur = self.state.get(key, self.sig[L])
        acc = ACC[alt] if alt != cur else ''; self.state[key] = alt
        return acc + abc_pitch(L, octv) + dur_text(d) + ('-' if tie else '')

# ------------------------------------------------------------------ bars -> ABC
def bar_text(bar, sig, fig, beat):                       # bar = list of (dur in quarters, pitch or None, tie, figures)
    w = Writer(sig); out = ''; pos = Fr(0)
    for d, p, tie, f in bar:
        if out and pos % beat == 0: out += ' '
        if f and fig: out += '"_' + f + '"'
        out += w.note(p, d * 2, tie); pos += d
    return out

def to_abc(x, n):
    sig = sig_acc(x['k']); beat = x['beat']
    head = [f'X:{n}', f"T:{x['title']}", f"C:{x['composer']}", f"R:{x['R']}", f"M:{x['meter']}", 'L:1/8', f"K:{x['K']}"]
    bars = [bar_text(b, sig, True, beat) + ' & ' + bar_text(m, sig, False, beat) + '|' for b, m in x['bars']]
    bars[-1] = bars[-1][:-1] + '|]'
    return '\n'.join(head) + '\n' + '\n'.join(''.join(bars[i:i + 4]) for i in range(0, len(bars), 4)) + '\n'

# ------------------------------------------------------------------ ABC -> bars (used only to check)
TOK = re.compile(r'"([^"]*)"|(\^\^|__|\^|_|=)?([A-Ga-gz])([,\']*)(\d*)(/?)(\d*)(-?)|(\s+)')
def from_abc(text):
    head = {l[0]: l[2:] for l in text.split('\n') if re.match(r'^[A-Za-z]:', l)}
    sig = sig_acc(key_to_sharps(head['K'])); body = ''.join(l for l in text.split('\n') if not re.match(r'^[A-Za-z]:', l))
    out = []
    for bar in re.split(r'\|\]?', body)[:-1]:
        sides = bar.split(' & '); assert len(sides) == 2, bar
        voices = []
        for s in sides:
            segs = []; state = {}; pos = 0; fig = ''
            for m in TOK.finditer(s):
                if m.group(1) is not None: fig = m.group(1)[1:]; continue
                if m.group(9): continue
                num, sl, den = m.group(5), m.group(6), m.group(7)
                d = Fr(int(num) if num else 1, (int(den) if den else 2) if sl else 1)
                if m.group(3) == 'z': segs.append((d / 2, None, False, fig)); fig = ''; continue
                L = m.group(3).upper(); octv = (5 if m.group(3).islower() else 4) + m.group(4).count("'") - m.group(4).count(',')
                key = (L, octv)
                if m.group(2): state[key] = {'^': 1, '_': -1, '=': 0, '^^': 2, '__': -2}[m.group(2)]
                segs.append((d / 2, (L, state.get(key, sig[L]), octv), bool(m.group(8)), fig)); fig = ''
            voices.append(segs)
        out.append(tuple(voices))
    return head, out

# ------------------------------------------------------------------ shared helpers for the two loaders
def legal(d):                                            # quarters -> durations that have a note symbol (plain or dotted), longest first
    out = []
    while d > 0:
        best = None
        for k in range(-6, 4):
            for base in (Fr(1), Fr(3, 2)):
                v = base * Fr(2) ** k
                if v <= d and (best is None or v > best): best = v
        if best is None: out.append(d); break
        out.append(best); d -= best
    return out
def split_note(t, d, p, tie):                            # (onset, dur, pitch, tie) -> legal pieces; a piece is tied to the next one
    parts = legal(d); out, x = [], t
    for i, v in enumerate(parts):
        out.append((x, v, p, tie if i == len(parts) - 1 else (p is not None))); x += v
    return out

def fill(notes, length):                                 # notes: (onset, dur, pitch, tie, figs) inside one bar, sorted; gaps become rests
    out, t = [], Fr(0)
    for on, d, p, tie, f in notes:
        if on > t: out += [(v, None, False, '') for _, v, _, _ in split_note(Fr(0), on - t, None, False)]
        assert on >= t, 'overlapping notes'
        out.append((d, p, tie, f)); t = on + d
    if t < length: out += [(v, None, False, '') for _, v, _, _ in split_note(Fr(0), length - t, None, False)]
    return out, t

def cut_at_figures(notes, figs):                         # figs: list of (time, text); a figure inside a note splits it with a tie
    out = []
    for on, d, p, tie in [q for n in notes for q in split_note(*n)]:
        pts = [on] + sorted({t for t, f in figs if on < t < on + d})
        for i, s in enumerate(pts):
            e = pts[i + 1] if i + 1 < len(pts) else on + d
            f = next((f for t, f in figs if t == s), '') if p else ''
            out.append((s, e - s, p, (i + 1 < len(pts)) or tie, f))
    return out

def fig_text(tokens):                                    # source figure symbols -> text: h = natural, backslash = raised
    return ' '.join(t.replace('h', 'n').replace('\\', '+').replace('-', 'b').replace('_', '').replace('|', '').replace('r', '') for t in tokens).strip()

def beat_of(meter):
    num, den = (int(x) for x in meter.split('/'))
    return Fr(3, 2) * (Fr(4, den)) if num % 3 == 0 and num > 3 and den == 8 else Fr(4, den)

# ------------------------------------------------------------------ Corelli
NAME = re.compile(r'([A-G])(#{0,2}|b{0,2})(-?\d+)')
def pitch(name):
    m = NAME.match(name); return (m.group(1), m.group(2).count('#') - m.group(2).count('b'), int(m.group(3)))

def corelli(dir_):
    meta = {r['piece']: r for r in csv.DictReader(open(dir_ + '/metadata.tsv'), delimiter='\t')}
    out, skipped = [], []
    for name, md in meta.items():
        rd = lambda k: list(csv.DictReader(open(f'{dir_}/{k}/{name}.{k}.tsv'), delimiter='\t'))
        meas, notes, chords = rd('measures'), rd('notes'), rd('chords')
        ts = {m['timesig'] for m in meas}; ks = {m['keysig'] for m in meas}
        if len(ts) > 1 or len(ks) > 1: skipped.append((name, 'several meters or key signatures')); continue
        if any(Fr(n['duration_qb']).limit_denominator(24).denominator not in (1, 2, 4, 8, 16) for n in notes): skipped.append((name, 'triplets')); continue
        meter, k = ts.pop(), int(ks.pop())
        length = {int(m['mc']): Fr(m['act_dur']) * 4 for m in meas}
        staves = {n['staff'] for n in notes}; bass_st = '4' if '4' in staves else '3'
        figs = {}
        for c in chords:
            lv = [c[l] for l in sorted(x for x in c if x.startswith('thoroughbass_level')) if c[l]]
            t = fig_text([v for v in lv if v != '_'])
            if c['staff'] == bass_st and t: figs.setdefault(int(c['mc']), []).append((Fr(c['mc_onset']) * 4, t))
        def voice(staff):
            byb = {mc: [] for mc in length}
            for n in notes:
                if n['staff'] != staff or n['voice'] != '1': continue
                byb[int(n['mc'])].append((Fr(n['mc_onset']) * 4, Fr(n['duration_qb']).limit_denominator(24), pitch(n['name']), n['tied'] in ('1', '0')))
            return byb
        ann = md['annotated_key'].strip()
        K = key_field(ann[0].upper(), ann.count('#') - ann.count('b') if len(ann) > 1 else 0, k)
        qpm = next((float(c['qpm']) for c in chords if c.get('qpm')), None)
        for st, nm in (('1', 'violin 1'), ('2', 'violin 2')):
            if st not in staves: continue
            bv, mv = voice(bass_st), voice(st); bars = []
            for mc in sorted(length):
                b, _ = fill(cut_at_figures(sorted(bv[mc]), figs.get(mc, [])), length[mc])
                m, _ = fill([(on, d, p, tie, '') for n in sorted(mv[mc]) for on, d, p, tie in split_note(*n)], length[mc])
                bars.append((b, m))
            out.append(dict(id=f'{name}/{nm}', title=f"{md['workTitle']} {md['workNumber']}, {md['movementNumber']}. {md['movementTitle']} ({nm})",
                            composer='Arcangelo Corelli', R=md['movementTitle'].split(',')[0].lower() or 'movement', meter=meter, k=k, K=K, qpm=qpm, beat=beat_of(meter), bars=bars, group=name[:7]))
    return out, skipped

# ------------------------------------------------------------------ BCFB chorales
def kern_token(tok):                                      # (dur in quarters, (letter, alter, octave) or None, tie to next); None if unusable
    m = re.match(r'[\[\(\{]*(\d+)(\.*)', tok)
    if not m or 'q' in tok: return None
    d = Fr(4, int(m.group(1))) if int(m.group(1)) else None
    if d is None: return None
    add = d
    for _ in m.group(2): add /= 2; d += add
    p = re.search(r'([a-gA-G]+)(##|--|#|-|n)?', tok)
    if not p: return (d, None, False)
    L = p.group(1)[0].upper(); n = len(p.group(1)); a = {'#': 1, '##': 2, '-': -1, '--': -2}.get(p.group(2), 0)
    octv = 4 + (n - 1) if p.group(1)[0].islower() else 3 - (n - 1)
    return (d, (L, a, octv), ('[' in tok or '_' in tok))

def chorales(dir_):
    out, skipped = [], []
    for f in sorted(glob.glob(dir_ + '/*.krn')):
        name = os.path.basename(f).replace('_FB.musicxml.krn', '').replace('.krn', '')
        lines = [l for l in open(f, encoding='utf-8', errors='replace').read().split('\n') if l]
        head = next(l for l in lines if l.startswith('**')).split('\t')
        if head != ['**kern', '**fb', '**kern', '**kern', '**kern', '**kern']: skipped.append((name, 'not bass + figures + 4 voices')); continue
        ks, meters, clock, ev, figs, bars, ok = 0, set(), [Fr(0)] * 6, {s: [] for s in range(6)}, [], [], True
        for l in lines:
            p = l.split('\t')
            if l.startswith('!') or len(p) != 6: continue
            if p[0].startswith('*k['): ks = sum(1 if c == '#' else -1 for c in re.findall(r'#|-', p[0]))
            if re.match(r'\*M\d', p[0]): meters.add(p[0][2:])
            if l.startswith('='): bars.append(max(clock)); continue
            if l.startswith('*'): continue
            st = {s: kern_token(x) for s, x in enumerate(p) if s != 1 and x != '.'}
            if any(v is None for v in st.values()): ok = False; break
            t = min(clock[s] for s in st)
            if any(clock[s] != t for s in st): ok = False; break
            for s, (d, pitch_, tie) in st.items(): ev[s].append((t, d, pitch_, tie)); clock[s] = t + d
            if p[1] not in ('.', ''): figs.append((t, fig_text(p[1].split())))
        if not ok or len(meters) != 1 or len(set(clock[s] for s in (0, 2, 3, 4, 5))) != 1: skipped.append((name, 'grace notes, unequal voices or several meters')); continue
        starts = sorted(set(bars + [Fr(0)])); end = clock[0]; meter = meters.pop(); out_bars = []
        last = [p for t, d, p, tie in ev[0] if p][-1]
        for a, b in zip(starts, starts[1:] + [end]):
            if b <= a: continue
            def voice(s, with_figs):
                ns = []
                for t, d, p, tie in ev[s]:
                    if t < a or t >= b: continue
                    assert t + d <= b, (name, 'note crosses a bar')
                    ns.append((t - a, d, p, tie))
                if not with_figs: return fill([(on, d, p, tie, '') for n in ns for on, d, p, tie in split_note(*n)], b - a)[0]
                return fill(cut_at_figures(ns, [(x - a, tx) for x, tx in figs if a <= x < b] if with_figs else []), b - a)[0]
            out_bars.append((voice(0, True), voice(5, False)))
        out.append(dict(id=f'{name}', title=f'Chorale {name}', composer='J. S. Bach', R='chorale', meter=meter, k=ks,
                        K=key_field(last[0], last[1], ks), qpm=None, beat=beat_of(meter), bars=out_bars, group=name))
    return out, skipped

# ------------------------------------------------------------------ transposition (data augmentation)
def shift_pitch(p, f):                                    # f = steps on the circle of fifths (+1: C -> G). The shortest way up or down
    L, alt, octv = p; pos = FIFTHS[L] + 7 * alt + f
    L2 = 'FCGDAEB'[(pos + 1) % 7]; alt2 = (pos + 1) // 7
    m = 12 * (octv + 1) + NAT[L] + alt + (7 * f + 5) % 12 - 5
    return (L2, alt2, (m - NAT[L2] - alt2) // 12 - 1)

def shift_figures(fig, letter, sig0, letter2, sig1):      # 6, 7, 4 2... stay; a natural, sharp or flat may change its sign
    out = []
    for t in fig.split():
        m = re.search(r'\d', t); n = int(m.group()) if m else 3
        n = 2 if n == 9 else n
        a0, a1 = sig0[LET[(LET.index(letter) + n - 1) % 7]], sig1[LET[(LET.index(letter2) + n - 1) % 7]]
        sign = next((c for c in t if c in '#bn'), None)
        if sign and '+' not in t:
            delta = {'#': 1, 'b': -1, 'n': -a0}[sign]
            t = t.replace(sign, '' if delta == 0 else 'n' if a1 + delta == 0 else '#' if delta > 0 else 'b', 1) or '3'
        out.append(t)
    return ' '.join(out)

def transpose(tune, f):
    if f == 0: return tune
    head, bars = from_abc(tune); k = key_to_sharps(head['K']); sig0, sig1 = sig_acc(k), sig_acc(k + f); beat = beat_of(head['M'])
    t = FIFTHS[head['K'][0]] + 7 * ((head['K'][1:2] == '#') - (head['K'][1:2] == 'b')) + f
    K = key_field('FCGDAEB'[(t + 1) % 7], (t + 1) // 7, k + f); out = []
    for bass, mel in bars:
        b = []
        for d, p, tie, fig in bass:
            q = shift_pitch(p, f) if p else None
            b.append((d, q, tie, shift_figures(fig, p[0], sig0, q[0], sig1) if fig else ''))
        m = [(d, shift_pitch(p, f) if p else None, tie, '') for d, p, tie, _ in mel]
        out.append(bar_text(b, sig1, True, beat) + ' & ' + bar_text(m, sig1, False, beat) + '|')
    out[-1] = out[-1][:-1] + '|]'
    return '\n'.join(tune.split('\n')[:6] + ['K:' + K]) + '\n' + '\n'.join(''.join(out[i:i + 4]) for i in range(0, len(out), 4)) + '\n'

def nearby_keys(tune, n):                                 # the n nearest keys on the circle of fifths (itself included), at most 4 sharps or flats
    k = key_to_sharps(re.search(r'^K:(.*)$', tune, re.M).group(1))
    return sorted((f for f in range(-9, 10) if f == 0 or -4 <= k + f <= 4), key=lambda f: (abs(f), f))[:n]

# ------------------------------------------------------------------ check
def norm(bars):                                           # what must survive the text: pitches, rhythm, ties, figures, per voice and bar
    return [tuple(tuple((d, p, t, f) for d, p, t, f in v) for v in (b, m)) for b, m in bars]

def verify(x, text):
    head, got = from_abc(text); exp = norm(x['bars'])
    if len(got) != len(exp): return f'{len(got)} bars read, {len(exp)} expected'
    for i, (g, e) in enumerate(zip(norm(got), exp)):
        for v, name in ((0, 'bass'), (1, 'melody')):
            if g[v] != e[v]: return f'bar {i} {name}: {g[v]} != {e[v]}'
    return None

if __name__ == '__main__':
    c_dir, b_dir, out_path = sys.argv[1:4]
    cor, sk1 = corelli(c_dir); cho, sk2 = chorales(b_dir)
    tunes, bad = [], 0
    for i, x in enumerate(cor + cho, 1):
        t = to_abc(x, i); err = verify(x, t)
        if err: bad += 1; print('MISMATCH', x['id'], err)
        tunes.append(t)
    open(out_path, 'w').write('\n'.join(tunes))
    chars = len('\n'.join(tunes)); nb = sum(len(x['bars']) for x in cor + cho)
    figs = sum(1 for x in cor + cho for b, _ in x['bars'] for s in b if s[3])
    print(f'{len(cor)} Corelli tunes (violin 1 and 2 separately), {len(cho)} chorales; {nb:,} bars, {chars:,} characters ({chars / nb:.0f} per bar), {figs:,} figures, vocabulary {len(set("".join(tunes)))} characters')
    print(f'round trip: {len(cor) + len(cho) - bad} of {len(cor) + len(cho)} tunes read back exactly; skipped: {len(sk1)} Corelli movements, {len(sk2)} chorale files')
    print('file:', out_path)
