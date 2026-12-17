"""Blind listening page: E2 (first version) vs E2b, same prompts and seeds, plus the real choruses.
usage: python make_ab.py E2b_notebook.ipynb e2b_ckpt.pt e2_ckpt.pt jazz_abc.txt out.html"""
import json, sys, re, random, html
import torch, torch.nn as nn, torch.nn.functional as F, math, numpy as np
nb_path, e2b_path, e2_path, data_path, out_path = sys.argv[1:6]
cells = json.load(open(nb_path))['cells']
def cell_starting(prefix):
    return next(''.join(c['source']) for c in cells if ''.join(c['source']).startswith(prefix))
g = {}
helper2 = cell_starting('#@title Helper 2')
exec(helper2.split('# ------------------------------------------------------------------ sheet music + audio')[0]
     .replace('from IPython.display import HTML, display', ''), g)
exec('import torch, torch.nn as nn, torch.nn.functional as F, math\n' + cell_starting('class CausalSelfAttention'), g)
exec('def make_prompt' + helper2.split('def make_prompt')[1], g)
gen_src = cell_starting('@torch.no_grad()\ndef generate')
device = torch.device('mps' if torch.backends.mps.is_available() else 'cpu')
g['device'] = device

def load(path, key):
    run = torch.load(path, map_location='cpu', weights_only=False)
    m = g['MusicGPT'](**run['config']).to(device)
    m.load_state_dict(run['checkpoints'][key]); m.eval()
    voc = run['vocab']
    env = dict(g, number2letter=dict(enumerate(voc)), encode=lambda s, l2n={c: i for i, c in enumerate(voc)}: [l2n[c] for c in s])
    exec('import torch, torch.nn.functional as F\n' + gen_src, env)
    return m, env['generate'], run
e2, gen_e2, run_e2 = load(e2_path, 3000)
e2b, gen_e2b, run_e2b = load(e2b_path, 'best')
print('E2b best step', run_e2b['losses']['best_step'])

tunes = open(data_path).read().strip().split('\n\n')
def solo_of(t): return re.search(r'^T:(.*)$', t, re.M).group(1) + ' / ' + re.search(r'^C:(.*)$', t, re.M).group(1)
solos = sorted(set(solo_of(t) for t in tunes)); random.Random(42).shuffle(solos); val = set(solos[:len(solos)//10])
val_tunes = [t for t in tunes if solo_of(t) in val]
check_abc = g['check_abc']

def chord_tone_share(abc):
    """share of notes (duration-weighted) whose pitch class is in the current chord (root, 3rd, 5th, 7th)."""
    head, body = g['split_abc'](abc)
    QUAL = {'maj7': [0,4,7,11], '6': [0,4,7,9], 'm7': [0,3,7,10], 'm6': [0,3,7,9], 'm7b5': [0,3,6,10], 'dim7': [0,3,6,9],
            'dim': [0,3,6], 'm': [0,3,7], 'sus': [0,5,7,10], '7': [0,4,7,10], '': [0,4,7]}
    NAT = dict(C=0, D=2, E=4, F=5, G=7, A=9, B=11)
    def pcs(ch):
        m = re.match(r'([A-G])([#b]?)(.*)', ch)
        if not m: return None
        root = (NAT[m.group(1)] + {'#': 1, 'b': -1, '': 0}[m.group(2)]) % 12
        q = m.group(3).split('/')[0]
        for k in ('maj7', 'maj9', 'maj13', 'm7b5', 'dim7', 'dim', 'm6', 'm7', 'm9', 'm11', 'm', 'sus', '6', '7', '9', '13', 'aug', '+'):
            if q.startswith(k):
                k = {'maj9': 'maj7', 'maj13': 'maj7', 'm9': 'm7', 'm11': 'm7', '9': '7', '13': '7', 'aug': '', '+': ''}.get(k, k)
                if k == 'm' and q.startswith('maj7', 1): k = 'm'
                return {(root + i) % 12 for i in QUAL[k]}
        return {(root + i) % 12 for i in QUAL['']}
    # key signature
    key = head.get('K', 'C'); 
    KEYS = {'C':0,'G':1,'D':2,'A':3,'E':4,'B':5,'F#':6,'C#':7,'F':-1,'Bb':-2,'Eb':-3,'Ab':-4,'Db':-5,'Gb':-6,'Cb':-7}
    km = re.match(r'([A-G][#b]?)(m|dor|mix)?', key); tonic, mode = km.group(1), km.group(2) or ''
    rel = {'m': 3, 'dor': -2, 'mix': 5, '': 0}[mode]
    pc_t = (NAT[tonic[0]] + {'#':1,'b':-1}.get(tonic[1:], 0) + rel) % 12
    names = {0:'C',1:'Db',2:'D',3:'Eb',4:'E',5:'F',6:'Gb',7:'G',8:'Ab',9:'A',10:'Bb',11:'B'}
    fifths = KEYS[names[pc_t]]
    sig = {l: 0 for l in 'CDEFGAB'}
    for l in ('FCGDAEB'[:fifths] if fifths > 0 else 'BEADGCF'[:-fifths]): sig[l] = 1 if fifths > 0 else -1
    tot = hit = 0.0; cur = None; acc_state = {}
    for m in re.finditer(r'"([^"]*)"|(\^|_|=)?([A-Ga-g])([,\']*)(\d*)(/*)(\d*)|(\|)', body):
        if m.group(1) is not None:
            cur = pcs(m.group(1)); continue
        if m.group(8):
            acc_state = {}; continue
        letter = m.group(3); oct_ = m.group(4); kk = letter + oct_
        if m.group(2): acc_state[kk] = {'^': 1, '_': -1, '=': 0}[m.group(2)]
        a = acc_state.get(kk, sig[letter.upper()])
        pc = (NAT[letter.upper()] + a) % 12
        d = int(m.group(5)) if m.group(5) else 1
        if m.group(6): d /= int(m.group(7)) if m.group(7) else 2 ** len(m.group(6))
        if cur is None: continue
        tot += d; hit += d * (pc in cur)
    return hit / tot if tot else float('nan')

def header_of(t): return '\n'.join(t.split('\n')[:8]) + '\n'
EXAMPLES = ['Ornithology', 'Blue Train', 'My Funny Valentine', 'Lady Bird']
prompts = [(ex, header_of(next(t for t in val_tunes if f'\nT:{ex}\n' in t)), next(t for t in val_tunes if f'\nT:{ex}\n' in t)) for ex in EXAMPLES]
prompts.append(('Blues for E2 (the Part 4 prompt)', g['make_prompt'](), None))

sections = []
rng = random.Random(7)
for name, prompt, real in prompts:
    items = []
    for seed in (1, 2):
        torch.manual_seed(seed); a = gen_e2(e2, prompt, temperature=0.8)
        torch.manual_seed(seed); b = gen_e2b(e2b, prompt, temperature=0.8)
        pair = [('E2', a), ('E2b', b)]; rng.shuffle(pair)
        items.append(pair)
    sections.append((name, prompt, real, items))
    print('done', name, flush=True)

# numbers: 20 samples per model from two prompts, form = number of bars of the chorus
stats = []
for name, prompt, real in [prompts[1], prompts[4], prompts[0]]:
    for label, gen, m in (('E2', gen_e2, e2), ('E2b', gen_e2b, e2b)):
        rows = []
        for seed in range(100, 120):
            torch.manual_seed(seed); t = gen(m, prompt, temperature=0.8); c = check_abc(t)
            rows.append((c['n_bars'], c['bar_ok'], c['finished'], chord_tone_share(t)))
        nb_ = [r[0] for r in rows]
        stats.append(dict(prompt=name, model=label, bars_ok=np.mean([r[1] for r in rows]), finished=np.mean([r[2] for r in rows]),
                          median_bars=int(np.median(nb_)), bars=nb_, chord_tones=np.nanmean([r[3] for r in rows]),
                          real_bars=check_abc(real)['n_bars'] if real else None))
    print('stats', name, flush=True)
real_ct = np.nanmean([chord_tone_share(t) for t in val_tunes])

def player(abc, uid, title):
    return f'''<div class="item"><div class="lab">{html.escape(title)}</div><div id="abc-{uid}" class="sheet"></div><div id="audio-{uid}" class="audio"></div>
<script>tunes.push(["{uid}", {json.dumps(abc)}]);</script></div>'''
body, n = [], 0
for name, prompt, real, items in sections:
    body.append(f'<section><h2>{html.escape(name)}</h2><pre class="prompt">{html.escape(prompt.strip())}</pre>')
    if real:
        n += 1; body.append(player(real, n, 'Real chorus (reference, never seen by either model)'))
    for k, pair in enumerate(items):
        for lab, (who, abc) in zip('AB', pair):
            n += 1; c = check_abc(abc)
            body.append(player(abc, n, f'Seed {k+1} · sample {lab}') .replace('</div><div id=', f' <span class="who" data-who="{who}">({who} · {c["n_bars"]} bars · {100*c["bar_ok"]:.0f}% bars ok · finished {c["finished"]})</span></div><div id=', 1))
    body.append('</section>')
rows = ''.join(f"<tr><td>{html.escape(s['prompt'])}</td><td>{s['model']}</td><td>{100*s['bars_ok']:.0f}%</td><td>{100*s['finished']:.0f}%</td>"
               f"<td>{s['median_bars']}{'' if s['real_bars'] is None else ' (real: %d)' % s['real_bars']}</td><td>{100*s['chord_tones']:.0f}%</td>"
               f"<td style='font-size:12px'>{' '.join(map(str, sorted(s['bars'])))}</td></tr>" for s in stats)
page = f'''<!doctype html><html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>E2 vs E2b listening</title>
<link rel="stylesheet" href="https://cdn.jsdelivr.net/npm/abcjs@6.4.4/abcjs-audio.css">
<style>body{{font-family:system-ui,sans-serif;max-width:980px;margin:0 auto;padding:16px;background:#fafafa;color:#222}}
section{{background:#fff;border:1px solid #ddd;border-radius:8px;padding:12px 16px;margin:16px 0}}
.item{{margin:14px 0;border-top:1px solid #eee;padding-top:8px}} .lab{{font-weight:600;margin-bottom:4px}}
.sheet{{background:#fff}} .prompt{{background:#f3f3f3;padding:6px;font-size:12px}} .who{{font-weight:400;color:#06c;display:none}}
body.reveal .who{{display:inline}} table{{border-collapse:collapse;font-size:14px}} td,th{{border:1px solid #ddd;padding:4px 8px}}
button{{font-size:15px;padding:6px 12px}}</style></head><body>
<h1>E2 vs E2b: blind listening</h1>
<p>Same prompts and seeds, temperature 0.8. E2 = the first version (one key, context 256, step 3,000). E2b = 12 keys, context 1,024, best checkpoint (step {run_e2b['losses']['best_step']}).
In each pair, A and B are in random order. Listen, note which one you prefer, then press the button.</p>
<p><button onclick="document.body.classList.toggle('reveal')">Show / hide which is which</button></p>
{''.join(body)}
<section><h2>Numbers (20 samples per model and prompt)</h2>
<table><tr><th>prompt</th><th>model</th><th>bars with the right length</th><th>finished</th><th>median chorus length (bars)</th><th>chord tones*</th><th>all chorus lengths</th></tr>{rows}</table>
<p>*Duration-weighted share of notes that are root, 3rd, 5th or 7th of the current chord symbol. Real validation choruses: {100*real_ct:.0f}%.</p></section>
<script src="https://cdn.jsdelivr.net/npm/abcjs@6.4.4/dist/abcjs-basic-min.js"></script>
<script>var tunes = window.tunes || [];</script>
<script>
tunes.forEach(function(p) {{
  var t = ABCJS.renderAbc("abc-" + p[0], p[1], {{responsive: "resize"}})[0];
  if (ABCJS.synth.supportsAudio()) {{
    var c = new ABCJS.synth.SynthController();
    c.load("#audio-" + p[0], null, {{displayPlay: true, displayProgress: true, displayRestart: true}});
    c.setTune(t, false, {{swing: 66, chordsOff: false}});
  }}
}});
</script></body></html>'''
page = page.replace('<body>\n<h1>', '<body>\n<script>var tunes = [];</script>\n<h1>', 1)
open(out_path, 'w').write(page)
print('wrote', out_path)
