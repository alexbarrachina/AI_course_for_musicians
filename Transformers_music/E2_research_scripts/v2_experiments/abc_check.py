"""Light ABC checker for the jazz-ABC dialect: bar durations and pitches."""
import re
from fractions import Fraction as Fr

NOTE_RE = re.compile(r"""
    (?P<chord>"[^"\n]*")                                  # chord symbol
  | (?P<tuplet>\((?P<p>[2-9])(?::(?P<q>\d*))?(?::(?P<r>\d*))?)
  | (?P<note>(?P<acc>\^\^|__|[_=^])?(?P<letter>[A-Ga-gzx])(?P<oct>[,']*)
             (?P<num>\d*)(?P<slash>/*)(?P<den>\d*))
  | (?P<bar>\|\]|\|\||:\||\|:|\|)
  | (?P<tie>-)
  | (?P<space>\s+)
""", re.X)


def parse_dur(num, slash, den):
    d = Fr(int(num)) if num else Fr(1)
    if slash:
        d /= (int(den) if den else 2 ** len(slash))
    return d


def split_header(abc):
    head, body = {}, []
    for line in abc.strip().split('\n'):
        m = re.match(r'^([A-Za-z]):(.*)$', line)
        if m and not body:
            head[m.group(1)] = m.group(2).strip()
        elif line.strip() and not line.startswith('%'):
            body.append(line)
    return head, '\n'.join(body)


def check_abc(abc):
    """Return dict: n_bars, good_bars (correct length), errors (unparsed chars), chords."""
    head, body = split_header(abc)
    try:
        num, den = (int(x) for x in head.get('M', '4/4').split('/'))
        L = Fr(head.get('L', '1/8'))
        bar_len = Fr(num, den) / L
    except Exception:
        bar_len = Fr(8)
    pos, errors, bars, chords = 0, 0, [], []
    t = Fr(0)
    tup_left, tup_factor = 0, Fr(1)
    while pos < len(body):
        m = NOTE_RE.match(body, pos)
        if not m:
            errors += 1
            pos += 1
            continue
        pos = m.end()
        if m.group('chord'):
            chords.append(m.group('chord')[1:-1])
        elif m.group('tuplet'):
            p = int(m.group('p'))
            q = int(m.group('q')) if m.group('q') else (3 if p in (2, 4, 8) else 2)
            r = int(m.group('r')) if m.group('r') else p
            tup_left, tup_factor = r, Fr(q, p)
        elif m.group('note'):
            d = parse_dur(m.group('num'), m.group('slash'), m.group('den'))
            if tup_left:
                d *= tup_factor
                tup_left -= 1
            t += d
        elif m.group('bar'):
            if t > 0:
                bars.append(t)
            t = Fr(0)
    if t > 0:
        bars.append(t)
    good = sum(1 for b in bars if b == bar_len)
    return dict(n_bars=len(bars), good_bars=good,
                bar_ok=good / len(bars) if bars else 0.0,
                errors=errors, chords=chords, finished=body.rstrip().endswith('|]'))


if __name__ == '__main__':
    import sys
    text = open(sys.argv[1]).read()
    recs = [r for r in text.strip().split('\n\n') if r.strip()]
    tot = good = err = 0
    bad = []
    for r in recs:
        c = check_abc(r)
        tot += c['n_bars']; good += c['good_bars']; err += c['errors']
        if c['good_bars'] != c['n_bars'] or c['errors']:
            bad.append(r)
    print('records', len(recs), 'bars', tot, 'good', good, 'parse errors', err, 'bad records', len(bad))
    if bad:
        print(bad[0][:800])
