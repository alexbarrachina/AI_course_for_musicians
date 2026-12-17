#@title Helper 2: listen, check, memorization (run me, no need to read)
import json, re, uuid
from fractions import Fraction as Fr
from IPython.display import HTML, display

# ------------------------------------------------------------------ check an ABC tune
_ABC_TOKEN = re.compile(r"""
    (?P<chord>"[^"\n]*")
  | (?P<tuplet>\((?P<p>[2-9])(?::(?P<q>\d*))?(?::(?P<r>\d*))?)
  | (?P<note>(?P<acc>\^\^|__|[_=^])?(?P<letter>[A-Ga-gzx])(?P<oct>[,']*)(?P<num>\d*)(?P<slash>/*)(?P<den>\d*))
  | (?P<bar>\|\]|\|\||:\||\|:|\|)
  | (?P<tie>-)
  | (?P<space>\s+)
""", re.X)


def split_abc(abc):
    """Return (header dict, body text) of one ABC tune."""
    head, body = {}, []
    for line in abc.strip().split('\n'):
        m = re.match(r'^([A-Za-z]):(.*)$', line)
        if m and not body:
            head[m.group(1)] = m.group(2).strip()
        elif line.strip() and not line.startswith('%'):
            body.append(line)
    return head, '\n'.join(body)


def abc_body(abc):
    return split_abc(abc)[1]


def check_abc(abc):
    """Check one tune. Returns a dict with
       n_bars    : number of bars
       bar_ok    : fraction of bars whose duration fits the meter (M: and L: headers)
       errors    : number of characters that are not valid ABC (for this simple dialect)
       finished  : True if the tune ends with |]
       chords    : list of chord symbols"""
    head, body = split_abc(abc)
    try:
        num, den = (int(x) for x in head.get('M', '4/4').split('/'))
        bar_len = Fr(num, den) / Fr(head.get('L', '1/8'))
    except Exception:
        bar_len = Fr(8)
    pos, errors, bars, chords = 0, 0, [], []
    t, tup_left, tup_factor = Fr(0), 0, Fr(1)
    while pos < len(body):
        m = _ABC_TOKEN.match(body, pos)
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
            d = Fr(int(m.group('num'))) if m.group('num') else Fr(1)
            if m.group('slash'):
                d /= int(m.group('den')) if m.group('den') else 2 ** len(m.group('slash'))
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
    return dict(n_bars=len(bars), bar_ok=good / len(bars) if bars else 0.0, errors=errors,
                finished=body.rstrip().endswith('|]'), chords=chords)


# ------------------------------------------------------------------ memorization check
def longest_common_substring(sample, corpus):
    """Longest piece of `sample` that also appears somewhere in `corpus`."""
    best, L = '', 1
    for i in range(len(sample)):
        while i + L <= len(sample) and sample[i:i + L] in corpus:
            best = sample[i:i + L]
            L += 1
    return best


# ------------------------------------------------------------------ sheet music + audio
_ABCJS = "https://cdn.jsdelivr.net/npm/abcjs@6.4.4/dist/abcjs-basic-min.js"
_ABCJS_CSS = "https://cdn.jsdelivr.net/npm/abcjs@6.4.4/abcjs-audio.css"


# ------------------------------------------------------------------ what the player gets
# abcjs 6.4.4 has two bugs that we work around in the audio only (the sheet shows the tune as written):
#  1. after a note tied in from the previous bar, it forgets that note's accidental for the rest of
#     the bar (in K:Bb, z7=e-|=e fe plays the last e as Eb): so every note gets its own accidental;
#  2. it reads # in a chord name as a sharp sign and then does not find C7#9, C9#11... (it plays a
#     bare triad), and it plays Cm11 with a major 7th and C7alt, Caug with a natural 5th.
_NAT = dict(C=0, D=2, E=4, F=5, G=7, A=9, B=11)
_MAJOR_FIFTHS = {'C': 0, 'G': 1, 'D': 2, 'A': 3, 'E': 4, 'B': 5, 'F#': 6, 'C#': 7,
                 'F': -1, 'Bb': -2, 'Eb': -3, 'Ab': -4, 'Db': -5, 'Gb': -6, 'Cb': -7}
_FLAT_NAMES = ['C', 'Db', 'D', 'Eb', 'E', 'F', 'Gb', 'G', 'Ab', 'A', 'Bb', 'B']


def abc_key_signature(k):
    """'Eb' -> {'B': -1, 'E': -1, 'A': -1, others 0}. Understands m, dor, mix."""
    m = re.match(r'\s*([A-G][#b]?)(mix|maj|min|dor|m)?', k or 'C')
    sig = {l: 0 for l in 'CDEFGAB'}
    if not m:
        return sig
    tonic = _NAT[m.group(1)[0]] + {'#': 1, 'b': -1}.get(m.group(1)[1:], 0)
    rel = {'m': 3, 'min': 3, 'dor': -2, 'mix': 5}.get(m.group(2) or '', 0)
    f = _MAJOR_FIFTHS.get(_FLAT_NAMES[(tonic + rel) % 12], 0)
    for l in ('FCGDAEB'[:f] if f > 0 else 'BEADGCF'[:-f]):
        sig[l] = 1 if f > 0 else -1
    return sig


_PIANO_OK = {'', 'm', '7', 'm7', 'maj7', 'm7b5', '6', 'm6', '7b9', 'sus4', '7sus4', 'dim', 'dim7',
             '7#5', '9', '13', '69', '9sus4', '13sus4', 'maj9'}   # chord names abcjs plays right


def _piano_quality(q):
    """a chord quality abcjs plays right, as close as possible to q"""
    if q in _PIANO_OK:
        return q
    if q.startswith('m7b5'):
        return 'm7b5'
    if q.startswith('dim'):
        return 'dim7' if '7' in q else 'dim'
    if q.startswith('mmaj') or q.startswith('mM'):
        return '-maj7'
    if q.startswith('m') and not q.startswith('maj'):
        return 'm6' if q.startswith('m6') else 'm7' if re.search(r'7|9|11|13', q) else 'm'
    if q.startswith('maj'):
        return 'maj9' if '9' in q else 'maj7'
    if 'sus' in q:
        return '7sus4' if re.search(r'7|9|11|13', q) else 'sus4'
    if q.startswith('aug') or q.startswith('+'):
        return '7#5' if '7' in q else '+'
    if 'alt' in q or '#5' in q or 'b13' in q:
        return '7#5'
    if q[:1] in ('7', '9') or q[:2] in ('11', '13'):
        return '7b9' if 'b9' in q else '7'
    if q.startswith('6'):
        return '6'
    return ''


def playback_abc(abc):
    """The tune as abcjs should play it: an accidental on every note, chord names abcjs knows."""
    lines = abc.strip('\n').split('\n')
    i = 0
    while i < len(lines) and re.match(r'^[A-Za-z]:', lines[i]):
        i += 1
    head, body = lines[:i], '\n'.join(lines[i:])
    sig = abc_key_signature(([l[2:] for l in head if l.startswith('K:')] or ['C'])[-1])
    seen, out, pos = {}, [], 0
    while pos < len(body):
        m = _ABC_TOKEN.match(body, pos)
        if not m:
            out.append(body[pos])
            pos += 1
            continue
        tok, pos = m.group(0), m.end()
        if m.group('bar'):
            seen = {}
        elif m.group('chord'):
            c = re.match(r'"([A-G][#b]?)([^/"]*)(/[^"]*)?"$', tok)
            if c:
                tok = '"' + c.group(1) + _piano_quality(c.group(2)) + (c.group(3) or '') + '"'
        elif m.group('note') and m.group('letter') not in 'zx':
            L, key = m.group('letter'), (m.group('letter'), m.group('oct'))
            acc = {'^': 1, '_': -1, '=': 0, '^^': 2, '__': -2}[m.group('acc')] if m.group('acc') \
                else seen.get(key, sig[L.upper()])
            seen[key] = acc
            tok = {1: '^', -1: '_', 0: '=', 2: '^^', -2: '__'}[acc] + tok[len(m.group('acc') or ''):]
        out.append(tok)
    return '\n'.join(head) + ('\n' if head else '') + ''.join(out)


def show_abc(abc, swing=66, chords=True, midi_name='tune'):
    """Show sheet music with a play button and a MIDI download link (abcjs, runs in your browser).
       swing: 50 = straight 8ths, 66 = triplet swing.  chords: play the chord symbols too."""
    uid = uuid.uuid4().hex[:8]
    display(HTML(f"""
<link rel="stylesheet" href="{_ABCJS_CSS}">
<div id="abc-{uid}" style="background:white;color:black"></div>
<div id="audio-{uid}" style="max-width:600px"></div>
<div id="midi-{uid}" style="font-size:13px;margin:4px 0"></div>
<div id="warn-{uid}" style="color:#b00;font-size:12px"></div>
<script>
(function() {{
  var abc = {json.dumps(abc)}, audio = {json.dumps(playback_abc(abc))};
  function go() {{
    var tune = ABCJS.renderAbc("abc-{uid}", abc, {{responsive: "resize", add_classes: true}})[0];
    var w = tune.warnings || [];
    document.getElementById("warn-{uid}").innerHTML = w.length ? ("ABC warnings: " + w.length + "<br>" + w.slice(0, 5).join("<br>")) : "";
    var played = ABCJS.parseOnly(audio)[0];
    var opts = {{swing: {int(swing)}, chordsOff: {str(not chords).lower()}}};
    if (ABCJS.synth.supportsAudio()) {{
      var ctl = new ABCJS.synth.SynthController();
      ctl.load("#audio-{uid}", null, {{displayPlay: true, displayProgress: true, displayRestart: true, displayLoop: true}});
      ctl.setTune(played, false, opts);
    }}
    var link = ABCJS.synth.getMidiFile(played, Object.assign({{midiOutputType: "link", fileName: "{midi_name}"}}, opts));
    document.getElementById("midi-{uid}").innerHTML = "&#11015; " + link;
  }}
  if (window.ABCJS) {{ go(); }} else {{
    var s = document.createElement("script"); s.src = "{_ABCJS}"; s.onload = go;
    document.head.appendChild(s);
  }}
}})();
</script>"""))


def make_prompt(soloist='Charlie Parker (as)', style='bebop, swing', tempo=200, key='Bb',
                title='Blues for E2', first_bars=''):
    """Build the header of a chorus. Whatever you put here is what the model continues."""
    return (f'X:1\nT:{title}\nC:{soloist}\nR:{style}\nM:4/4\nL:1/8\n'
            f'Q:1/4={tempo}\nK:{key}\n{first_bars}')