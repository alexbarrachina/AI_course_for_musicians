"""
Question: do real baroque melodies follow their bass and figures more closely than real jazz solos follow their chords?
Supported if: Corelli's lift is at least 10 points above the jazz lift and their 95 % ranges do not overlap,
  and at least 75 % of Corelli's strong-beat notes fit.
Refuted if: Corelli's lift is at most 3 points above the jazz lift. Anything else: weak evidence.
Data: DCML Corelli (149 movements, op. 1, 3, 4), BCFB chorales (Bach, only the files with exactly bass, figures and 4 voices),
  jazz choruses from E2_teacher/jazz_abc.txt. No model is involved. Nothing was used to choose the settings before the run.
Method: take the melody note that sounds at each strong beat (beats 1 and 3 of 4/4 bars; held notes count, rests are skipped).
  It fits if its pitch class is in the chord. Chord: jazz = the last chord symbol; baroque = the bass note plus its figures
  (no figure = a plain triad). Same test with the chord moved by 5 and by 7 semitones: the fit expected by chance.
Measure: fit % minus moved fit % (lift, in points). It is fair because 4-note jazz chords fit more notes by chance than triads.
Exploratory rows: the same with the figures ignored (bass only) and over every note onset.
Uncertainty: 95 % range from resampling whole pieces (jazz solos, Corelli sonatas, chorales) 2,000 times.
Run: python strong_beat_fit.py CORELLI_DIR BCFB_KERN_DIR JAZZ_ABC NOTEBOOK
Size and time: 78 Corelli movements, 95 chorales, 1,257 choruses; 6 s on the M1.
Results: strong_beat_fit__2026-11-24.txt next to this script.
Result (2026-11-24): supported. Corelli violin 1 fits 94 % of strong-beat notes (lift 60.5 points) against 53 % (lift 13.2) for jazz;
with the figures ignored the lift is still 25-29, about twice the jazz lift. See the results file.
"""
import csv, glob, json, os, random, re, sys
from fractions import Fraction as Fr
import numpy as np

corelli, bcfb, jazz_file, notebook = sys.argv[1:5]
HERE = os.path.dirname(os.path.abspath(__file__)); OUT = os.path.join(HERE, 'strong_beat_fit__2026-11-24.txt')
STRONG = {Fr(0), Fr(2)}                         # beats 1 and 3 in quarter notes, 4/4 only
NAT = dict(C=0, D=2, E=4, F=5, G=7, A=9, B=11); LET = 'CDEFGAB'

# ---------------------------------------------------------------- figured bass -> pitch classes
def sig_acc(k):                                 # key signature (number of sharps) -> accidental of every letter
    order = 'FCGDAEB'; a = dict.fromkeys(LET, 0)
    for l in (order[:k] if k > 0 else order[::-1][:-k]): a[l] += 1 if k > 0 else -1
    return a

def realize(letter, figs, sig, bass_pc):        # figs: list of figure tokens; returns the set of pitch classes
    nums = {}
    for f in figs:
        m = re.search(r'\d', f); n = int(m.group()) if m else 3
        n = 2 if n == 9 else n - 7 if n > 9 else n
        pre, post = (f[:m.start()], f[m.start() + 1:]) if m else (f, '')
        acc = '#' if any(c in pre + post for c in '#+\\') else 'b' if any(c in pre + post for c in 'b-') else 'n' if any(c in pre + post for c in 'hn') else ''
        nums[n] = acc
    if not nums: nums = {3: '', 5: ''}
    if set(nums) == {4, 2} or set(nums) == {2}: nums.setdefault(6, '')
    if set(nums) == {6}: nums[3] = ''
    if set(nums) == {3} or set(nums) == {5}: nums.setdefault(3, ''); nums.setdefault(5, '')
    if set(nums) == {4}: nums[5] = ''
    if set(nums) in ({7}, {2, 7}) or set(nums) == {9}: nums.setdefault(3, ''); nums.setdefault(5, '')
    if set(nums) == {6, 5}: nums[3] = ''
    if set(nums) == {4, 3}: nums[6] = ''
    if set(nums) == {2, 4}: nums[6] = ''
    i = LET.index(letter); out = {bass_pc}
    for n, acc in nums.items():
        L = LET[(i + n - 1) % 7]
        a = 0 if acc == 'n' else sig[L] + (1 if acc == '#' else -1 if acc == 'b' else 0)
        out.add((NAT[L] + a) % 12)
    return out

# ---------------------------------------------------------------- Corelli (DCML tables)
def load_corelli():
    pieces = []
    for f in sorted(glob.glob(corelli + '/notes/*.notes.tsv')):
        name = os.path.basename(f).split('.')[0]
        rd = lambda k: list(csv.DictReader(open(f.replace('/notes/', f'/{k}/').replace('.notes.', f'.{k}.')), delimiter='\t'))
        meas = rd('measures')
        if {m['timesig'] for m in meas} != {'4/4'}: continue
        ks = int(meas[0]['keysig']); sig = sig_acc(ks)
        notes = rd('notes'); chords = rd('chords')
        parse = lambda x: Fr(x)
        voices = {}
        for s in {n['staff'] for n in notes}:
            voices[s] = sorted((parse(n['quarterbeats']), parse(n['quarterbeats']) + parse(n['duration_qb']), int(n['tpc']), int(n['midi']), parse(n['mn_onset']) * 4)
                               for n in notes if n['staff'] == s and n['quarterbeats'] and n['voice'] == '1')
        bass_st = '4' if '4' in voices else '3'
        figs = sorted((parse(c['quarterbeats']), [c[l] for l in sorted(k for k in c if k.startswith('thoroughbass_level')) if c[l]])
                      for c in chords if c['staff'] == bass_st and any(c[l] for l in c if l.startswith('thoroughbass_level')) and c['quarterbeats'])
        pieces.append((name, voices, bass_st, figs, sig))
    return pieces

def tpc_letter(tpc): return 'FCGDAEB'[(tpc + 1) % 7]

def strong_points(voice):                       # melody note sounding at each strong beat; onset in bar is known for the note itself
    ev = []
    for on, off, tpc, midi, bar_on in voice:
        t = on; pos = bar_on
        while True:                             # a held note also counts at later strong beats of the same bar
            if pos in STRONG and pos < 4: ev.append((t, (midi % 12)))
            nxt = [s for s in STRONG if s > pos]
            if not nxt: break
            step = min(nxt) - pos; t += step; pos += step
            if t >= off: break
    return ev

def bass_at(voice, t):
    for on, off, tpc, midi, _ in voice:
        if on <= t < off: return on, off, tpc, midi % 12
    return None

def corelli_points(piece, staff, mode='figures'):  # mode: figures | triad (figures ignored) | consonant (3rd, 5th, 6th, octave) | all (every onset)
    name, voices, bass_st, figs, sig = piece
    voice = voices.get(staff, []); res = []
    evs = [(on, midi % 12) for on, off, tpc, midi, pos in voice] if mode == 'all' else strong_points(voice)
    for t, pc in evs:
        b = bass_at(voices[bass_st], t)
        if b is None: continue
        fs = [f for (ft, f) in figs if b[0] <= ft <= t]
        fig = [] if mode == 'triad' else ['3', '5', '6'] if mode == 'consonant' else [x for x in (fs[-1] if fs else []) if x not in ('_', '-')]
        res.append((pc, realize(tpc_letter(b[2]), fig, sig, b[3])))
    return res

# ---------------------------------------------------------------- BCFB (kern)
def kern_note(tok):
    if tok == '.' or 'q' in tok: return None
    d = re.match(r'[\[\(]*(\d+)(\.*)', tok)
    base = Fr(4, int(d.group(1))) if d and int(d.group(1)) else None
    if base is None: return None
    dur = base; add = base
    for _ in d.group(2): add /= 2; dur += add
    m = re.search(r'[a-gA-G]+', tok)
    if not m: return (dur, None, None)
    L = m.group()[0].upper(); up = m.group()[0].isupper(); n = len(m.group())
    acc = tok[m.end():m.end() + 1]; a = 1 if acc == '#' else -1 if acc == '-' else 0
    if acc == '#' and tok[m.end() + 1:m.end() + 2] == '#': a = 2
    if acc == '-' and tok[m.end() + 1:m.end() + 2] == '-': a = -2
    octave = (3 - (n - 1)) if up else (4 + (n - 1))
    return (dur, L, (NAT[L] + a) % 12)

def load_bcfb():
    out = []
    for f in sorted(glob.glob(bcfb + '/*.krn')):
        lines = [l for l in open(f, encoding='utf-8', errors='replace').read().split('\n') if l]
        head = next(l for l in lines if l.startswith('**')).split('\t')
        if head != ['**kern', '**fb', '**kern', '**kern', '**kern', '**kern']: continue
        clock = [Fr(0)] * 6; ev = {s: [] for s in range(6)}; fb = []; sig = sig_acc(0); meters = set(); bars = []; ok = True
        for l in lines:
            p = l.split('\t')
            if l.startswith('!') or len(p) != 6: continue
            if p[0].startswith('*k['): sig = sig_acc(sum(1 if c == '#' else -1 for c in re.findall(r'#|-', p[0])))
            if re.match(r'\*M\d', p[0]): meters.add(p[0][2:])
            if l.startswith('='): bars.append(max(clock)); continue
            if l.startswith('*'): continue
            toks = [x if s == 1 else kern_note(x) for s, x in enumerate(p)]
            started = [clock[s] for s in (0, 2, 3, 4, 5) if p[s] != '.']
            if len(set(started)) > 1: ok = False
            t = min(started) if started else max(clock)
            for s in (0, 2, 3, 4, 5):
                if p[s] == '.': continue
                if toks[s] is None: ok = False; continue
                d, L, pc = toks[s]; ev[s].append((t, t + d, L, pc)); clock[s] = t + d
            if p[1] not in ('.', ''): fb.append((t, p[1]))
        bars = sorted(set(bars + [Fr(0)])); end = max(clock)
        if ok and meters == {'4/4'}: out.append((os.path.basename(f), ev, fb, sig, bars, end))
    return out

def bar_offsets(bars, end):                     # for each bar: (start, position of its first beat) ; None = a bar that cannot be placed
    lens = [b - a for a, b in zip(bars, bars[1:] + [end])]; off = []
    for i, ln in enumerate(lens):
        if ln >= 4: off.append(Fr(0) if ln == 4 else None)
        elif i == 0 or (ln > 0 and i > 0 and lens[i - 1] + ln == 4): off.append(4 - ln)
        else: off.append(None)
    return off

def bcfb_points(piece, spine):
    name, ev, fb, sig, bars, end = piece
    off = bar_offsets(bars, end); res = []
    for on, stop, L, pc in ev[spine]:
        if pc is None: continue
        i = max(j for j, b in enumerate(bars) if b <= on)
        if off[i] is None: continue
        pos = on - bars[i] + off[i]
        for s in STRONG:
            if not (pos <= s): continue
            t = on + (s - pos)
            if t >= stop: continue
            bass = next(((o, f_, l, p) for o, f_, l, p in ev[0] if o <= t < f_ and p is not None), None)
            if bass is None: continue
            fs = [f for (ft, f) in fb if bass[0] <= ft <= t]
            fig = [x.replace('|', '') for x in fs[-1].split()] if fs else []
            res.append((pc, realize(bass[2], [x for x in fig if x not in ('_', '-', 'r')], sig, bass[3])))
    return res

# ---------------------------------------------------------------- jazz (ABC)
nb_cells = [''.join(c['source']) for c in json.load(open(notebook))['cells']]
exec(next(c for c in nb_cells if c.startswith('#@title Helper 2')).replace('from IPython.display import HTML, display', ''))
FIFTHS = dict(zip('F C G D A E B'.split(), range(-1, 6)))
MODE = {'': 0, 'maj': 0, 'm': -3, 'min': -3, 'dor': -2, 'mix': -1, 'phr': -4, 'lyd': 1, 'aeo': -3, 'loc': -5}
def jazz_sig(key):
    m = re.match(r'([A-G])([#b]?)(.*)', key); k = FIFTHS[m.group(1)] + 7 * (m.group(2) == '#') - 7 * (m.group(2) == 'b')
    mo = m.group(3).strip(); mo = 'm' if mo.startswith('m') and not mo.startswith(('maj', 'mix')) else mo
    return sig_acc(max(-7, min(7, k + MODE.get(mo.lower()[:3] if mo not in ('m',) else 'm', 0))))

CHORD = [(('mmaj', 'mM'), (0, 3, 7)), (('maj7', 'maj9', 'maj13'), (0, 4, 7, 11)), (('m7b5',), (0, 3, 6, 10)), (('dim7',), (0, 3, 6, 9)),
         (('dim',), (0, 3, 6)), (('m6',), (0, 3, 7, 9)), (('m7', 'm9', 'm11'), (0, 3, 7, 10)), (('m',), (0, 3, 7)), (('sus',), (0, 5, 7, 10)),
         (('6',), (0, 4, 7, 9)), (('7', '9', '13'), (0, 4, 7, 10))]
def chord_pcs(ch):
    m = re.match(r'([A-G][#b]?)([^/]*)', ch)
    if not m: return None
    q = m.group(2); r = (NAT[m.group(1)[0]] + {'#': 1, 'b': -1}.get(m.group(1)[1:], 0)) % 12
    for names, iv in CHORD:
        if q.startswith(names) and not (names == ('m',) and q.startswith('maj')): return {(r + i) % 12 for i in iv}
    return {(r + i) % 12 for i in (0, 4, 7)}

def jazz_points(t):                             # events: (pitch class, chord) at strong beats; also (pc, chord, weight) for the sanity check
    head, body = split_abc(t); sig = jazz_sig(head.get('K', 'C'))
    chord = None; state = {}; pos = Fr(0); pts = []; tot = hit = 0; prev = None; trip = 0
    for m in re.finditer(r'"([^"]*)"|(\^|_|=)?([A-Ga-gz])([,\']*)(\d*)(/*)(\d*)(-?)|(\|)|(\(3)|(-)', body):
        if m.group(1) is not None:
            c = chord_pcs(m.group(1)); chord = c if c else chord; continue
        if m.group(9): state = {}; pos = Fr(0); continue
        if m.group(10): trip = 3; continue
        if m.group(11): continue
        L = m.group(3); d = Fr(int(m.group(5)) if m.group(5) else 1)
        if m.group(6): d /= (int(m.group(7)) if m.group(7) else 2 ** len(m.group(6)))
        d = d / 2                               # L:1/8 -> quarter notes
        if trip: d = d * 2 / 3; trip -= 1
        if L == 'z': pos += d; prev = None; continue
        key = L + m.group(4)
        if m.group(2): state[key] = {'^': 1, '_': -1, '=': 0}[m.group(2)]
        pc = (NAT[L.upper()] + state.get(key, sig[L.upper()])) % 12
        if chord:
            w = d; tot += w; hit += w * (pc in chord)
            for s in STRONG:                    # strong beats sounding inside this note
                if pos <= s < pos + d and s < 4: pts.append((pc, chord))
        pos += d
    return pts, (tot, hit)

# ---------------------------------------------------------------- measure
rng = random.Random(0)
def counts(points):                              # hits with the real chord, with it moved 5, 7, and mean of any k; and number of notes
    hits = [sum(pc in {(x + k) % 12 for x in ch} for pc, ch in points) for k in range(12)]
    return np.array([hits[0], hits[5], hits[7], np.mean(hits[1:]), len(points)], float)

def report(title, groups):                      # groups: {cluster name: points}; resampling whole clusters
    C = np.array([counts(p) for p in groups.values() if p])
    def stats(c):
        n = c[:, 4].sum(); return 100 * c[:, 0].sum() / n, 100 * (c[:, 1] + c[:, 2]).sum() / 2 / n
    real, moved = stats(C); boot = np.array([stats(C[np.random.randint(0, len(C), len(C))]) for _ in range(2000)])
    q = lambda a: f'{np.percentile(a, 2.5):.1f} to {np.percentile(a, 97.5):.1f}'
    per = sum(c[0] - (c[1] + c[2]) / 2 > 0 for c in C)
    return (title, len(C), int(C[:, 4].sum()), real, q(boot[:, 0]), moved, 100 * C[:, 3].sum() / C[:, 4].sum(), real - moved, q(boot[:, 0] - boot[:, 1]), int(per))

np.random.seed(0)
lines = []
def say(s): print(s); lines.append(s)
say(__doc__.strip().split('\n')[0])
say(f'Run 2026-11-24 on real data only (no model). Corelli {os.popen(f"git -C {corelli} rev-parse --short HEAD").read().strip()}, BCFB {os.popen(f"git -C {bcfb} rev-parse --short HEAD").read().strip()}')

# sanity check: jazz parser against E2's own duration-weighted chord-tone share (real solos 52 %)
jz = [t for t in open(jazz_file).read().strip().split('\n\n')]
tot = hit = 0; jazz_groups = {}
solo_of = lambda t: re.search(r'^T:(.*)$', t, re.M).group(1) + ' / ' + re.search(r'^C:(.*)$', t, re.M).group(1)
for t in jz:
    pts, (a, b) = jazz_points(t); tot += a; hit += b; jazz_groups.setdefault(solo_of(t), []).extend(pts)
say(f'Check: jazz parser, duration-weighted chord tones over all notes = {float(100 * hit / tot):.1f} % (E2 research notes: 52-53 % on real solos)')

cor = load_corelli()
bc = load_bcfb()
rows = []
def corelli_row(nm, staff, mode='figures'):
    g = {}
    for p in cor: g.setdefault(p[0][:7], []).extend(corelli_points(p, staff, mode))
    rows.append(report(nm, g))
corelli_row('Corelli violin 1 (main)', '1'); corelli_row('Corelli violin 2', '2')
g = {}
for p in bc: g.setdefault(p[0][:-4], []).extend(bcfb_points(p, 5))
rows.append(report('Bach chorale soprano', g))
g = {}
for p in bc: g.setdefault(p[0][:-4], []).extend(bcfb_points(p, 4))
rows.append(report('Bach chorale alto (check)', g))
rows.append(report('Jazz solos', jazz_groups))
corelli_row('Corelli v1, bass only: triad', '1', 'triad'); corelli_row('Corelli v1, bass only: 3 5 6 8', '1', 'consonant'); corelli_row('Corelli v1, every note onset', '1', 'all')
say(f'Corelli 4/4 movements used: {len(cor)} of 149. BCFB files used: {len(bc)} of 143 (kept: bass, figures, 4 voices).')
say(f'{"":26s} {"pieces":>6s} {"notes":>6s} {"fit %":>6s} {"95%":>15s} {"moved 4th/5th %":>15s} {"moved any %":>11s} {"LIFT":>6s} {"95% of lift":>16s} {"pieces with lift>0":>18s}')
for r in rows:
    say(f'{r[0]:26s} {r[1]:6d} {r[2]:6d} {r[3]:6.1f} {r[4]:>15s} {r[5]:15.1f} {r[6]:11.1f} {r[7]:6.1f} {r[8]:>16s} {r[9]:>11d}/{r[1]}')
say('Main measure: LIFT of Corelli violin 1 against LIFT of Jazz solos. Everything else is exploratory, including the last three rows.')
open(OUT, 'a').write('\n'.join(lines) + '\n\n'); print('wrote', OUT)
