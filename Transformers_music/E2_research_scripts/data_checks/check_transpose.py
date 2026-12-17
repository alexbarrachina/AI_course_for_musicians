"""Check that every tune of jazz_abc_12keys.txt is an exact transposition of its original.

An independent ABC reader turns each tune into notes (onset, length, MIDI pitch, tie) and
chords (onset, root pitch class, rest of the name). A transposed copy is correct when it has
the same notes at the same times, every pitch moved by the same number of semitones, and every
chord at the same time with its root moved by that number (mod 12) and the same quality.
Usage: python3 check_transpose.py jazz_abc_12keys.txt jazz_abc.txt
"""
import re
import sys
from fractions import Fraction

NAT = dict(C=0, D=2, E=4, F=5, G=7, A=9, B=11)
SHARPS, FLATS = 'FCGDAEB', 'BEADGCF'
MAJ = {'C': 0, 'G': 1, 'D': 2, 'A': 3, 'E': 4, 'B': 5, 'F#': 6, 'C#': 7,
       'F': -1, 'Bb': -2, 'Eb': -3, 'Ab': -4, 'Db': -5, 'Gb': -6, 'Cb': -7}
MODE_OFFSET = {'': 0, 'm': -3, 'min': -3, 'dor': -2, 'mix': -1}   # fifths relative to major


def key_sig(k):
    tonic, mode = re.fullmatch(r'([A-G][#b]?)(.*)', k.strip()).groups()
    fifths = dict(F=-1, C=0, G=1, D=2, A=3, E=4, B=5)[tonic[0]] + 7 * (tonic.count('#') - tonic.count('b'))
    fifths += MODE_OFFSET[mode]
    sig = dict.fromkeys(NAT, 0)
    for l in (SHARPS[:fifths] if fifths > 0 else FLATS[:-fifths]):
        sig[l] = 1 if fifths > 0 else -1
    return sig


def root_pc(name):
    pc = NAT[name[0]]
    for a in name[1:]:
        pc += {'#': 1, 'b': -1}[a]
    return pc % 12


TOKEN = re.compile(r'"(?P<chord>[^"]*)"|\((?P<tup>\d)(?::(?P<q>\d+):(?P<r>\d+))?|(?P<bar>\|\]?)'
                   r'|(?P<acc>[_^=]*)(?P<note>[A-Ga-gz])(?P<oct>[,\']*)(?P<dur>\d*/?\d*)(?P<tie>-?)|\s+')


def parse(tune):
    lines = tune.strip().split('\n')
    head = {l[0]: l[2:] for l in lines if re.match(r'[A-Z]:', l)}
    body = ''.join(l for l in lines if not re.match(r'[A-Z]:', l))
    sig = key_sig(head['K'])
    t, state, tup_left, tup_ratio = Fraction(0), {}, 0, Fraction(1)
    notes, chords, pos = [], [], 0
    while pos < len(body):
        m = TOKEN.match(body, pos)
        if not m:
            raise ValueError(f'cannot read {body[pos:pos + 20]!r}')
        pos = m.end()
        if m['chord'] is not None:
            c = re.fullmatch(r'([A-G][#b]?)(.*?)(?:/([A-G][#b]?))?', m['chord'])
            if c is None:                                   # N.C.
                chords.append((t, None, m['chord'], None))
            else:
                chords.append((t, root_pc(c[1]), c[2], root_pc(c[3]) if c[3] else None))
        elif m['tup']:
            p = int(m['tup'])
            tup_left = int(m['r']) if m['r'] else p
            tup_ratio = Fraction(int(m['q']) if m['q'] else 2, p)
        elif m['bar']:
            state = {}
        elif m['note']:
            d = m['dur']
            if '/' in d:
                num, den = d.split('/')
                length = Fraction(int(num or 1), int(den or 2))
            else:
                length = Fraction(int(d or 1))
            if tup_left:
                length *= tup_ratio
                tup_left -= 1
            if m['note'] != 'z':
                letter = m['note'].upper()
                octave = 4 if m['note'].isupper() else 5
                octave += m['oct'].count("'") - m['oct'].count(',')
                where = (letter, octave)
                if m['acc']:
                    state[where] = {'_': -1, '=': 0, '^': 1, '__': -2, '^^': 2}[m['acc']]
                acc = state.get(where, sig[letter])
                notes.append((t, length, 12 * (octave + 1) + NAT[letter] + acc, bool(m['tie'])))
            t += length
    return head, notes, chords


def compare(orig, trans):
    """Return (shift, list of problems) for one transposed tune against its original."""
    ho, no, co = orig
    ht, nt, ct = trans
    problems = []
    for f in 'TCRMLQ':
        if ho.get(f) != ht.get(f):
            problems.append(f'header {f}: {ho.get(f)!r} vs {ht.get(f)!r}')
    if len(no) != len(nt):
        return None, problems + [f'{len(no)} notes vs {len(nt)} notes']
    shifts = {b[2] - a[2] for a, b in zip(no, nt)}
    shift = shifts.pop() if len(shifts) == 1 else None
    if shift is None:
        problems.append(f'pitches move by different amounts: {sorted(shifts | {0})[:8]}')
    if any((a[0], a[1], a[3]) != (b[0], b[1], b[3]) for a, b in zip(no, nt)):
        problems.append('note times, lengths or ties differ')
    if len(co) != len(ct):
        problems.append(f'{len(co)} chords vs {len(ct)} chords')
    else:
        for a, b in zip(co, ct):
            same_root = (a[1] is None and b[1] is None) or (shift is not None and a[1] is not None and b[1] is not None and (a[1] + shift) % 12 == b[1])
            same_bass = a[3] is None and b[3] is None or (
                a[3] is not None and b[3] is not None and shift is not None and (a[3] + shift) % 12 == b[3])
            if a[0] != b[0] or a[2] != b[2] or not same_root or not same_bass:
                problems.append(f'chord at {a[0]} differs: {a} vs {b}')
                break
    return shift, problems


def main(path12, path1):
    tunes12 = open(path12).read().strip().split('\n\n')
    tunes1 = open(path1).read().strip().split('\n\n')
    parsed12 = [parse(t) for t in tunes12]
    parsed1 = [parse(t) for t in tunes1]
    print(f'{len(tunes12)} tunes in the 12-key file, {len(tunes1)} in the original file')

    # group the 12-key file: one solo = n choruses in key 1, then the same n choruses in key 2, ...
    i, j, checked, bad, shift_count, solos = 0, 0, 0, [], {}, 0
    while i < len(parsed12):
        k0 = parsed12[i][0]['K']
        n = 1
        while i + n < len(parsed12) and parsed12[i + n][0]['K'] == k0 and \
                parsed12[i + n][0]['T'] == parsed12[i][0]['T']:
            n += 1
        originals = parsed12[i:i + n]
        # the first block must be the solo as played (same as the original file)
        for a, b in zip(originals, parsed1[j:j + n]):
            if a[1:] != b[1:] or a[0]['K'] != b[0]['K']:
                bad.append((i, 'first key block is not the original'))
        for blk in range(1, 12):
            keys = set()
            for c in range(n):
                idx = i + blk * n + c
                shift, problems = compare(originals[c], parsed12[idx])
                keys.add(parsed12[idx][0]['K'])
                checked += 1
                shift_count[shift] = shift_count.get(shift, 0) + 1
                if problems:
                    bad.append((idx, problems))
            if len(keys) != 1:
                bad.append((i + blk * n, f'block has several keys {keys}'))
        i += 12 * n
        j += n
        solos += 1
    print(f'{solos} solos, {checked} transposed choruses checked against their originals')
    print('semitones moved (shift: choruses):', dict(sorted(shift_count.items(), key=lambda x: (x[0] is None, x[0] or 0))))
    print(f'{len(bad)} problems')
    for idx, p in bad[:20]:
        print(f'  X:{idx + 1}:', p)


if __name__ == '__main__':
    main(*sys.argv[1:3])
