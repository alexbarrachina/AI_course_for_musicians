"""Weimar Jazz Database (SQLite) -> ABC notation, one record per chorus.

Teacher-side data preparation for E2. Rhythm is quantised per beat to either a
16th-note grid or an 8th-triplet grid (whichever fits the onsets better).
Swing is notated straight, as on a lead sheet.
"""
import re, sqlite3, unicodedata
import numpy as np
import pandas as pd

TPB = 12                      # ticks per beat (quarter): LCM of 4 (16ths) and 3 (triplets)
BAR = 4 * TPB                 # 4/4 only
LEGATO_GAP = 12              # gaps shorter than this (a quarter) are closed: notes are held until the next one
EXPLICIT_ACCIDENTALS = True  # every flat/sharp is written on the note (_B even in K:Bb): the model
                             # can read each pitch without remembering the key signature
CHORD_EVERY_BAR = True       # repeat the current chord at the start of every bar: the model always
                             # sees the harmony, even when a chord lasts for many bars

# ---------------------------------------------------------------- keys & spelling
LETTERS = 'CDEFGAB'
NAT_PC = dict(C=0, D=2, E=4, F=5, G=7, A=9, B=11)
SHARP_ORDER, FLAT_ORDER = 'FCGDAEB', 'BEADGCF'
MAJOR_FIFTHS = {'C': 0, 'G': 1, 'D': 2, 'A': 3, 'E': 4, 'B': 5, 'F#': 6, 'C#': 7,
                'F': -1, 'Bb': -2, 'Eb': -3, 'Ab': -4, 'Db': -5, 'Gb': -6, 'Cb': -7}
PC_NAME = {0: 'C', 1: 'Db', 2: 'D', 3: 'Eb', 4: 'E', 5: 'F', 6: 'Gb', 7: 'G', 8: 'Ab',
           9: 'A', 10: 'Bb', 11: 'B'}
MINOR_TONIC = {0: 'C', 1: 'C#', 2: 'D', 3: 'Eb', 4: 'E', 5: 'F', 6: 'F#', 7: 'G',
               8: 'G#', 9: 'A', 10: 'Bb', 11: 'B'}


def name_to_pc(n):
    pc = NAT_PC[n[0]]
    for a in n[1:]:
        pc += {'#': 1, 'b': -1}[a]
    return pc % 12


def parse_key(k, shift=0):
    """'Bb-maj' -> ('Bb', fifths); unknown / chromatic -> ('C', 0). shift: semitones up."""
    if not k or '-' not in k:
        k = (k or '') + '-maj'
    tonic, mode = k.split('-', 1)
    if not re.fullmatch(r'[A-G][#b]?', tonic) or mode == 'chrom':
        tonic, mode = 'C', 'maj'
    pc = (name_to_pc(tonic) + shift) % 12
    if mode == 'min':
        name = MINOR_TONIC[pc]
        return name + 'm', MAJOR_FIFTHS[PC_NAME[(pc + 3) % 12]]
    if mode == 'dor':
        return PC_NAME[pc] + 'dor', MAJOR_FIFTHS[PC_NAME[(pc - 2) % 12]]
    if mode == 'mix':
        return PC_NAME[pc] + 'mix', MAJOR_FIFTHS[PC_NAME[(pc + 5) % 12]]
    return PC_NAME[pc], MAJOR_FIFTHS[PC_NAME[pc]]   # maj, blues, ...


def transpose_note_name(n, shift, letter_shift, flats=True):
    """Transpose a note name ('F#', 'Bb') keeping the spelling of the interval when possible."""
    pc = (name_to_pc(n) + shift) % 12
    letter = LETTERS[(LETTERS.index(n[0]) + letter_shift) % 7]
    acc = (pc - NAT_PC[letter] + 6) % 12 - 6
    name = letter + {-1: 'b', 0: '', 1: '#'}[acc] if acc in (-1, 0, 1) else None
    if name in (None, 'Cb', 'Fb', 'E#', 'B#'):       # rare on lead sheets
        name = PC_NAME[pc] if flats else {1: 'C#', 3: 'D#', 6: 'F#', 8: 'G#', 10: 'A#'}.get(pc, PC_NAME[pc])
    return name


def transpose_chord(c, shift, letter_shift, flats=True):
    """Transpose a Jazzomat chord ('F#-7', 'Bb79b/D')."""
    if not shift or c in ('NC', ''):
        return c
    m = re.fullmatch(r'([A-G][#b]?)(.*?)(?:/([A-G][#b]?))?', c)
    if not m:
        return c
    root, q, bass = m.groups()
    out = transpose_note_name(root, shift, letter_shift, flats) + q
    if bass:
        out += '/' + transpose_note_name(bass, shift, letter_shift, flats)
    return out


def key_signature(fifths):
    sig = {l: 0 for l in LETTERS}
    if fifths > 0:
        for l in SHARP_ORDER[:fifths]:
            sig[l] = 1
    else:
        for l in FLAT_ORDER[:-fifths]:
            sig[l] = -1
    return sig


def spelling_table(key_name, fifths):
    """pitch class -> (letter, accidental) for this key."""
    sig = key_signature(fifths)
    lead = None
    if key_name.endswith('m') and not key_name.endswith('dor'):
        tonic = key_name[:-1]
        lead = ((name_to_pc(tonic) - 1) % 12, LETTERS[(LETTERS.index(tonic[0]) - 1) % 7])
    table = {}
    for pc in range(12):
        best = None
        for l in LETTERS:
            for acc in (-1, 0, 1):
                if (NAT_PC[l] + acc) % 12 != pc:
                    continue
                if acc == sig[l]:
                    score = 0
                elif lead and pc == lead[0] and l == lead[1]:
                    score = 0.5
                elif acc == 0:
                    score = 1
                elif l + str(acc) in ('C-1', 'F-1', 'E1', 'B1'):
                    score = 5
                else:
                    score = 2 if acc == -1 else 3      # jazz: prefer flats
                if best is None or score < best[0]:
                    best = (score, l, acc)
        table[pc] = best[1:]
    return table, sig


def abc_pitch(midi, table):
    letter, acc = table[midi % 12]
    octave = (midi - acc) // 12 - 1          # MIDI 60 = C4
    s = letter if octave <= 4 else letter.lower()
    if octave > 5:
        s += "'" * (octave - 5)
    if octave < 4:
        s += ',' * (4 - octave)
    return letter, acc, s


# ---------------------------------------------------------------- chords
TENSION = {'9b': 'b9', '9': '9', '9#': '#9', '11': '11', '11#': '#11', '13': '13', '13b': 'b13'}


def chord_name(c):
    """Jazzomat chord syntax -> common lead-sheet syntax (Cm7, Fmaj7, Bb7b9, ...)."""
    if c in ('NC', ''):
        return 'N.C.' if c else ''
    m = re.fullmatch(r'([A-G][#b]?)(.*?)(?:/([A-G][#b]?))?', c)
    if not m:
        return c
    root, q, bass = m.groups()
    out = None
    alt = q.endswith('alt')
    if alt:
        q = q[:-3]
    if q.startswith('m7b5'):
        out, rest = 'm7b5', q[4:]
    elif q.startswith('o7'):
        out, rest = 'dim7', q[2:]
    elif q.startswith('o'):
        out, rest = 'dim', q[1:]
    else:
        tri = ''
        if q.startswith('-'):
            tri, q = 'm', q[1:]
        elif q.startswith('+'):
            tri, q = '+', q[1:]
        elif q.startswith('sus'):
            tri, q = 'sus', q[3:]
        sev = ''
        for s in ('j7', '7', '69', '6'):
            if q.startswith(s):
                sev, q = s, q[len(s):]
                break
        tens = re.findall(r'(9b|9#|9|11#|11|13b|13)', q)
        tens = [TENSION[t] for t in tens]
        if tri == 'sus':
            base = {'': 'sus4', '7': '7sus4'}.get(sev, sev + 'sus4')
            if sev == '7' and '13' in tens:
                base = '13sus4'
            elif sev == '7' and '9' in tens:
                base = '9sus4'
            out = base
        elif tri == '+':
            out = 'aug' if sev == '' else '7#5'
        else:
            if sev == 'j7':
                sev = 'maj7'
            if sev in ('7', 'maj7') and tens:
                # 9 / 13 upgrade the chord name, altered tensions are appended
                plain = [t for t in tens if t in ('9', '11', '13')]
                altered = [t for t in tens if t not in plain]
                top = plain[-1] if plain else None
                if top:
                    sev = sev.replace('7', top) if not (top == '11' and tri == '') else sev + '#11'
                sev += ''.join(altered)
            elif sev == '' and tens:
                sev = 'add9' if '9' in tens else ''
            out = tri + sev
    if alt:
        out = out.replace('7', '7alt', 1) if '7' in out else out + '7alt'
    name = root + out
    if bass:
        name += '/' + bass
    return name


# ---------------------------------------------------------------- quantisation
def quantise_solo(mel, beats):
    """Return a monophonic list of [on_tick, off_tick, midi]; tick 0 = first bar of the solo."""
    bar0 = min(mel.bar.min(), beats.bar.min())
    gidx_beats = (beats.bar - bar0) * 4 + (beats.beat - 1)
    bt, bi = beats.onset.values, gidx_beats.values.astype(float)
    order = np.argsort(bt)
    bt, bi = bt[order], bi[order]
    last_dur = np.median(np.diff(bt[-9:])) if len(bt) > 2 else 0.5

    def time_to_beat(t):
        if t <= bt[-1]:
            return float(np.interp(t, bt, bi))
        return bi[-1] + (t - bt[-1]) / last_dur

    g = (mel.bar.values - bar0) * 4 + (mel.beat.values - 1)
    frac = (mel.tatum.values - 1) / mel.division.values
    on = g + frac
    off = np.array([time_to_beat(t) for t in (mel.onset + mel.duration).values])
    off = np.maximum(off, on + 0.05)
    pitch = mel.pitch.round().astype(int).values

    # choose the grid of every beat from the onsets that fall in it
    nbeats = int(np.ceil(max(off.max(), on.max()))) + 2
    errs = np.zeros((nbeats, 2))
    for o in on:
        b, f = int(np.floor(o)), o - np.floor(o)
        errs[b, 0] += abs(f * 4 - round(f * 4)) / 4
        errs[b, 1] += abs(f * 3 - round(f * 3)) / 3
    triplet = errs[:, 1] < errs[:, 0] - 0.02
    # a "triplet" beat with onsets only on 1 and 3 of the triplet (long-short) is a pair of
    # swung 8ths: write it straight, as on a lead sheet (swing is added back at playback)
    middle = np.zeros(nbeats, bool)
    for o in on:
        b, f = int(np.floor(o)), o - np.floor(o)
        if round(f * 3) == 1:
            middle[b] = True
    swing = triplet & ~middle
    triplet &= middle

    def snap(x):
        b = int(np.floor(x))
        f = x - b
        if triplet[b]:
            return b * TPB + int(round(f * 3)) * 4
        if swing[b]:
            return b * TPB + (0, 3, 6, 12)[int(round(f * 3))]
        return b * TPB + int(round(f * 4)) * 3

    notes = []
    for o, e, p in zip(on, off, pitch):
        notes.append([snap(o), snap(e), p, e - o])
    notes.sort(key=lambda n: (n[0], -n[3]))
    clean = []
    for n in notes:                                  # one note per onset (keep the longest)
        if clean and clean[-1][0] == n[0]:
            continue
        clean.append(n)
    for i, n in enumerate(clean):
        nxt = clean[i + 1][0] if i + 1 < len(clean) else None
        if n[1] <= n[0]:
            b = n[0] // TPB
            n[1] = n[0] + (4 if triplet[b] else 3)
        if nxt is not None:
            if n[1] > nxt or nxt - n[1] < LEGATO_GAP:  # overlap, or a short gap
                n[1] = nxt
    return [n[:3] for n in clean]


# ---------------------------------------------------------------- ABC writing
DUR_BIN = {3: '/', 6: '', 9: '3/', 12: '2', 18: '3', 24: '4', 36: '6', 48: '8'}
MERGEABLE = {6, 9, 12, 18, 24, 36, 48}


def bar_to_abc(bar_events, chords_at, table, sig):
    """bar_events: list of (start, end, midi|None, tie_out) in ticks, covering 0..BAR.
    chords_at: {beat_index: chord_name}. Returns the bar as ABC text (no bar line)."""
    # 1. split events at beat boundaries
    atoms = []
    for (s, e, p, to) in bar_events:
        b = s // TPB
        while s < e:
            be = min(e, (b + 1) * TPB)
            atoms.append(dict(beat=b, s=s, e=be, p=p, to=(p is not None) and (to if be == e else True)))
            s, b = be, b + 1
    # 2. grid of every beat: triplet if some boundary is not on the 16th grid
    for a in atoms:
        a['tri'] = False
    for b in range(4):
        bat = [a for a in atoms if a['beat'] == b]
        if any(a['s'] % 3 or a['e'] % 3 for a in bat):
            for a in bat:
                a['tri'] = True
    # 3. group atoms: one group per beat, but merge a tied note / rest across the beat
    #    boundary when the result is a simple duration starting on an 8th
    groups = []
    for a in atoms:
        first_in_beat = a['s'] == a['beat'] * TPB
        prev = groups[-1][-1] if groups else None
        if first_in_beat:
            can = (prev is not None and a['beat'] not in chords_at
                   and not prev['tri'] and not a['tri']
                   and prev['p'] == a['p'] and (prev['p'] is None or prev['to'])
                   and prev['s'] % 6 == 0
                   and (a['e'] - prev['s']) in MERGEABLE)
            if can:
                prev['e'], prev['to'] = a['e'], a['to']
                continue
            groups.append([a])
        else:
            groups[-1].append(a)
    # 4. write
    state = {}                     # accidentals last until the bar line (per letter + octave)
    out = []
    for grp in groups:
        txt = ''
        tri = grp[0]['tri']
        if tri:
            units = [(a['e'] - a['s']) // 4 for a in grp]
            txt += '(3' if units == [1, 1, 1] else '(3:2:%d' % len(units)
        for a in grp:
            b = a['s'] // TPB
            if a['s'] % TPB == 0 and b in chords_at:
                txt += '"%s"' % chords_at[b]
            ln = a['e'] - a['s']
            d = {4: '', 8: '2'}[ln] if tri else DUR_BIN[ln]
            if a['p'] is None:
                txt += 'z' + d
            else:
                letter, acc, s = abc_pitch(a['p'], table)
                if acc != state.get(s, sig[letter]) or (EXPLICIT_ACCIDENTALS and acc != 0):
                    txt += {-1: '_', 0: '=', 1: '^'}[acc]
                    state[s] = acc
                txt += s + d + ('-' if a['to'] else '')
        out.append(txt)
    return ' '.join(out)


def solo_to_records(mel, bts, key, min_notes=8, shift=0):
    """One solo -> list of ABC bodies, one per chorus. shift: transpose by this many semitones."""
    notes = [[s, e, p + shift] for s, e, p in quantise_solo(mel, bts)]
    bar0 = min(mel.bar.min(), bts.bar.min())
    key0, _ = parse_key(key)
    key_name, fifths = parse_key(key, shift)
    table, sig = spelling_table(key_name, fifths)
    letter_shift = LETTERS.index(key_name[0]) - LETTERS.index(key0[0])

    chords = {}
    for r in bts.itertuples():
        if r.chord:
            chords[(r.bar - bar0, r.beat - 1)] = chord_name(
                transpose_chord(r.chord, shift, letter_shift, flats=fifths <= 0))
    chorus_of_bar = {r.bar - bar0: max(1, r.chorus_id) for r in bts[bts.beat == 1].itertuples()}
    counts = pd.Series(chorus_of_bar).value_counts()
    last = max(counts.index)
    if counts[last] < 4 and last > 1:          # short tail -> previous chorus
        chorus_of_bar = {k: (last - 1 if v == last else v) for k, v in chorus_of_bar.items()}

    timeline = {}                              # bar -> [[s, e, p, tie_in, tie_out], ...]
    for (s, e, p) in notes:
        first = True
        while s < e:
            bar = s // BAR
            be = min(e, (bar + 1) * BAR)
            timeline.setdefault(bar, []).append([s - bar * BAR, be - bar * BAR, p, not first, be < e])
            s, first = be, False

    records, current_chord = [], None
    for ch in sorted(set(chorus_of_bar.values())):
        bars = sorted(b for b, c in chorus_of_bar.items() if c == ch)
        filled_bars, chord_bars = [], []
        for i, bar in enumerate(bars):
            evs = sorted(timeline.get(bar, []))
            filled, t = [], 0
            for s, e, p, ti, to in evs:
                if s > t:
                    filled.append((t, s, None, False))
                if i == 0 and ti:              # a note tied into a new record becomes a rest
                    p = None
                filled.append((s, e, p, to and i < len(bars) - 1))
                t = e
            if t < BAR:
                filled.append((t, BAR, None, False))
            ca = {bt: chords[(bar, bt)] for bt in range(4) if (bar, bt) in chords}
            filled_bars.append(filled)
            chord_bars.append(ca)
        has_notes = [any(f[2] is not None for f in fb) for fb in filled_bars]
        if sum(1 for fb in filled_bars for f in fb if f[2] is not None) < min_notes:
            for ca in chord_bars:
                for bt in sorted(ca):
                    current_chord = ca[bt]
            continue
        lo = has_notes.index(True)
        hi = len(has_notes) - has_notes[::-1].index(True)
        body = []
        for i in range(len(bars)):
            ca = chord_bars[i]
            if lo <= i < hi:
                if (i == lo or CHORD_EVERY_BAR) and 0 not in ca and current_chord:
                    ca = {0: current_chord, **ca}
                body.append(bar_to_abc(filled_bars[i], ca, table, sig))
            for bt in sorted(chord_bars[i]):
                current_chord = chord_bars[i][bt]
        lines = ['|'.join(body[j:j + 4]) + '|' for j in range(0, len(body), 4)]
        lines[-1] = lines[-1][:-1] + '|]'
        records.append(dict(chorus=ch, nbars=len(body), body='\n'.join(lines)))
    return records, key_name


def ascii(s):
    return unicodedata.normalize('NFKD', s or '').encode('ascii', 'ignore').decode().strip()


STYLE = dict(TRADITIONAL='traditional', SWING='swing era', BEBOP='bebop', COOL='cool',
             HARDBOP='hardbop', POSTBOP='postbop', FUSION='fusion', FREE='free')
FEEL = {'A:LATIN/B:SWING': 'latin-swing'}


def build_dataset(db_path, n_keys=1):
    """n_keys=1: the solos as played. n_keys=12: every solo in all 12 keys (data augmentation).
    For every key we shift up or down, whichever keeps the solo closer to the usual register
    of its instrument (a high trumpet solo is moved down rather than up)."""
    steps = [0, -1, 1, -2, 2, -3, 3, -4, 4, -5, 5, 6][:n_keys]
    con = sqlite3.connect(db_path)
    mel = pd.read_sql('select melid,onset,pitch,duration,bar,beat,tatum,division,num,denom from melody', con)
    beats = pd.read_sql('select melid,onset,bar,beat,signature,chord,chorus_id from beats', con)
    info = pd.read_sql('select * from solo_info', con).set_index('melid')
    bad = set(mel[(mel.num != 4) | (mel.denom != 4)].melid) | \
        set(beats[~beats.signature.isin(['', '4/4'])].melid)
    mel_by = dict(tuple(mel.groupby('melid')))
    beats_by = dict(tuple(beats.groupby('melid')))
    solo_mean = mel.groupby('melid').pitch.mean()
    inst_mean = solo_mean.groupby(info.instrument).median()       # usual register of each instrument
    out = []
    for melid in info.index:
        if melid in bad:
            continue
        inf = info.loc[melid]
        style = STYLE.get(inf['style'], (inf['style'] or '').lower())
        feel = FEEL.get(inf['rhythmfeel'], (inf['rhythmfeel'] or '').lower().replace('/', '-'))
        m, b = mel_by[melid].sort_values('onset'), beats_by[melid].sort_values('onset')
        recs = []
        centre = inst_mean[inf['instrument']] - solo_mean[melid]
        shifts = [min((s, s - 12, s + 12), key=lambda x: abs(x - centre)) if s else 0 for s in steps]
        for shift in shifts:
            rs, key_name = solo_to_records(m, b, inf['key'], shift=shift)
            recs += [dict(r, key=key_name, shift=shift) for r in rs]
        for r in recs:
            head = ['X:%d' % (len(out) + 1),
                    'T:%s' % ascii(inf['title']),
                    'C:%s (%s)' % (ascii(inf['performer']), inf['instrument']),
                    'R:%s, %s' % (style, feel),
                    'M:4/4', 'L:1/8',
                    'Q:1/4=%d' % round(inf['avgtempo']),
                    'K:%s' % r['key']]
            r['abc'] = '\n'.join(head) + '\n' + r['body']
            r.update(melid=int(melid), performer=ascii(inf['performer']), title=ascii(inf['title']),
                     style=style, feel=feel, tempo=round(inf['avgtempo']))
            out.append(r)
    return out


if __name__ == '__main__':
    import sys, time
    t0 = time.time()
    recs = build_dataset(sys.argv[1], n_keys=int(sys.argv[3]) if len(sys.argv) > 3 else 1)
    text = '\n\n'.join(r['abc'] for r in recs) + '\n'
    open(sys.argv[2], 'w').write(text)
    print(len(recs), 'records,', len(set(r['melid'] for r in recs)), 'solos,',
          len(text), 'chars,', len(set(text)), 'unique chars, %.1fs' % (time.time() - t0))
