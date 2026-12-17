"""Blind listening page: E2 (first version) vs E2b, same prompts and seeds, plus the real choruses.
usage: python make_ab.py E2b_notebook.ipynb e2b_ckpt.pt e2_ckpt.pt jazz_abc.txt out.html"""
import json, sys, re, random, html
import torch, torch.nn as nn, torch.nn.functional as F, math, numpy as np
nb_path, e2b_path, e2_path, data_path, out_path = sys.argv[1:6]
B_path = sys.argv[6]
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
eB, gen_eB, run_eB = load(B_path, 6000)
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


MODELS = [('E2', gen_e2, e2), ('E2b', gen_e2b, e2b), ('E2b long run', gen_eB, eB)]
sections = []
rng = random.Random(7)
for name, prompt, real in prompts:
    items = []
    for seed in (1, 2):
        trio = []
        for label, gen, m in MODELS:
            torch.manual_seed(seed); trio.append((label, gen(m, prompt, temperature=0.8)))
        rng.shuffle(trio); items.append(trio)
    sections.append((name, prompt, real, items))
    print('done', name, flush=True)
real_ct = np.nanmean([chord_tone_share(t) for t in val_tunes])

STATS = [  # 20 samples per model and prompt, seeds 100-119, temperature 0.8 (eval_ckpt.py)
 ('E2', '1 key · context 256 · 3,000 steps · 14 min', '1.137 (step 2,000)', [(85,65,17,44),(90,80,20,42),(91,85,19,40)]),
 ('A', '12 keys · context 256 · 3,000 steps · 13 min', '1.132 (step 2,800)', [(60,65,26,40),(63,65,27,37),(56,55,32,38)]),
 ('C', '1 key · context 1,024 · 3,000 steps · 21 min', '1.172 (step 3,000)', [(42,35,33,39),(42,50,35,37),(52,65,30,26)]),
 ('E2b', '12 keys · context 1,024 · 3,000 steps · 21 min', '1.153 (step 2,800)', [(61,65,19,35),(69,80,25,36),(68,65,28,38)]),
 ('E2b long run', '12 keys · context 1,024 · 6,000 steps · 44 min', '1.107 (step 6,000)', [(90,70,21,37),(91,80,25,34),(87,65,23,35)]),
]
def player(abc, uid, title, who=''):
    w = ' <span class="who">(%s)</span>' % html.escape(who) if who else ''
    return ('<div class="item"><div class="lab">%s%s</div><div id="abc-%d" class="sheet"></div><div id="audio-%d" class="audio"></div>'
            '<script>tunes.push(["%d", %s]);</script></div>') % (html.escape(title), w, uid, uid, uid, json.dumps(abc))
body, n = [], 0
for name, prompt, real, items in sections:
    body.append('<section><h2>%s</h2><pre class="prompt">%s</pre>' % (html.escape(name), html.escape(prompt.strip())))
    if real:
        n += 1; c = check_abc(real); body.append(player(real, n, 'Real chorus (reference, never seen by any model) · %d bars' % c['n_bars']))
    for k, trio in enumerate(items):
        for lab, (who, abc) in zip('ABC', trio):
            n += 1; c = check_abc(abc)
            body.append(player(abc, n, 'Seed %d · sample %s' % (k + 1, lab),
                               '%s · %d bars · %.0f%% bars right · finished: %s' % (who, c['n_bars'], 100 * c['bar_ok'], c['finished'])))
    body.append('</section>')
rows = ''
for label, cfg, vl, vals in STATS:
    for (pname, real_bars), (bo, fi, mb, ct) in zip([('Blue Train', 13), ('Blues for E2', None), ('Ornithology', 33)], vals):
        rows += '<tr><td>%s</td><td>%s</td><td>%s</td><td>%s</td><td>%d%%</td><td>%d%%</td><td>%d%s</td><td>%d%%</td></tr>' % (
            label, cfg, vl, pname, bo, fi, mb, '' if real_bars is None else ' (real %d)' % real_bars, ct)
TEMPLATE = open('ab_template.html').read()
page = (TEMPLATE.replace('@@BEST@@', str(run_e2b['losses']['best_step'])).replace('@@BODY@@', ''.join(body))
        .replace('@@ROWS@@', rows).replace('@@REALCT@@', '%.0f' % (100 * real_ct)))
open(out_path, 'w').write(page)
print('wrote', out_path)
