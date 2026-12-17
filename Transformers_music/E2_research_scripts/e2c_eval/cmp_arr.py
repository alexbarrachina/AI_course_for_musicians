import json, sys, re, collections, bisect
sys.path.insert(0, sys.argv[1])
from abc_analyze import parse_notes, pc_of
arr, played = json.load(open('arranged.json')), json.load(open('played_arr.json'))

def intended(q):
    """pitch classes (above the root) that belong to the chord name, tensions included"""
    if q.startswith('m7b5'): return {0, 3, 6, 10, 2, 5, 8}
    if q.startswith('dim7'): return {0, 3, 6, 9, 2, 5, 8, 11}
    if q.startswith('dim'): return {0, 3, 6, 9}
    minor = q.startswith('m') and not q.startswith('maj')
    rest = q[1:] if minor else q
    s = {0, 5 if 'sus' in q else 3 if minor else 4}
    if 'alt' in q: s |= {1, 3, 6, 8}
    elif q.startswith('aug') or '#5' in q or q.startswith('+'): s.add(8)
    elif 'b5' in q: s.add(6)
    else: s.add(7)
    if 'maj' in rest: s.add(11)
    elif rest[:1] in ('7', '9') or rest[:2] in ('11', '13') or 'alt' in q or re.match(r'sus4?(7|9|13)', rest): s.add(10)
    if re.match(r'(7|9|11|13)?sus', rest) and re.search(r'7|9|13', rest): s.add(10)
    if rest.startswith('6') or rest.startswith('69'): s.add(9)
    if re.search(r'(?<![b#])9', rest) or re.search(r'(?<![#])(11|13)', rest): s.add(2)
    if re.search(r'(?<![#])11', rest): s.add(5)
    if re.search(r'(?<![b])13', rest): s.add(9)
    for t, iv in (('b9', 1), ('#9', 3), ('#11', 6), ('b13', 8)):
        if t in rest: s.add(iv)
    return s

def chord_at(abc):
    """(time in 8ths, chord) of every chord symbol"""
    import abc_analyze as A
    from abc_check import split_header
    from fractions import Fraction as Fr
    _, body = split_header(abc)
    t, pos, tup_left, tup_f, times, chords = Fr(0), 0, 0, Fr(1), [], []
    while pos < len(body):
        m = A.TOK.match(body, pos)
        if not m: pos += 1; continue
        pos = m.end()
        if m.group('chord'): times.append(float(t)); chords.append(m.group('chord')[1:-1])
        elif m.group('tuplet'):
            p = int(m.group('p')); q = int(m.group('q')) if m.group('q') else (3 if p in (2, 4, 8) else 2)
            tup_left, tup_f = int(m.group('r')) if m.group('r') else p, Fr(q, p)
        elif m.group('note'):
            d = Fr(int(m.group('num'))) if m.group('num') else Fr(1)
            if m.group('slash'): d /= int(m.group('den')) if m.group('den') else 2 ** len(m.group('slash'))
            if tup_left: d *= tup_f; tup_left -= 1
            t += d
    return times, chords

res = collections.defaultdict(collections.Counter)
for s in arr:
    for ver in ('old', 'new'):
        for src, pl in zip(arr[s]['src'], played[s][ver]):
            _, ns = parse_notes(src)
            want = [n[2] for n in ns if n[2] is not None]
            mel = [p for p, t in pl[0]['notes']]
            r = res[(s, ver)]
            r['tunes'] += 1
            r['melody exact'] += want == mel
            if len(want) == len(mel): r['wrong notes'] += sum(a != b for a, b in zip(want, mel))
            r['notes'] += len(want)
            times, chords = chord_at(src)
            ev = collections.defaultdict(list)
            for p, t in pl[-1]['notes']:
                ev[t].append(p)
            for t, ps in ev.items():
                i = bisect.bisect_right(times, t * 8 + 1e-6) - 1
                c = chords[i] if i >= 0 else None
                m = re.match(r'([A-G][#b]?)([^/]*)', c or '')
                if not m: continue
                root, q = pc_of(m.group(1)), m.group(2)
                rel = {(p - root) % 12 for p in ps}
                if len(ps) < 3: continue                     # a bass "boom" note, not a chord
                ok = intended(q)
                r['piano chords'] += 1
                r['piano chord with a wrong note'] += bool(rel - ok)
                sev = ok & {9, 10, 11} if q not in ('', 'm', 'sus4', 'dim', 'aug', '+') else set()
                r['7th/6th missing'] += bool(sev and not (rel & sev))
for k, r in res.items():
    print('%-24s %-4s melody: %4d/%4d choruses exact, %4d wrong of %6d notes | piano: %5.2f%% chords with a wrong note, %5.2f%% missing the 7th/6th'
          % (k[0], k[1], r['melody exact'], r['tunes'], r['wrong notes'], r['notes'],
             100 * r['piano chord with a wrong note'] / max(r['piano chords'], 1), 100 * r['7th/6th missing'] / max(r['piano chords'], 1)))
