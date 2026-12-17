"""Training experiments with the notebook's own MusicGPT class.
usage: python train_v2.py NAME DATA_FILE [block=256] [batch=64] [steps=3000] [sched=none|cosine] [n_embd=256] [n_layer=4]"""
import sys, json, re, random, time, math
import numpy as np
import torch, torch.nn as nn, torch.nn.functional as F

NB = '/Volumes/DADES/Deep/IA_course/Transformers_music/E2_music_GPT_jazz.ipynb'
nb = json.load(open(NB))
exec('\n'.join(''.join(c['source']) for c in nb['cells']
               if c['cell_type'] == 'code' and 'class MusicGPT' in ''.join(c['source'])))

name, data_file = sys.argv[1], sys.argv[2]
kw = dict(a.split('=') for a in sys.argv[3:])
block, batch, steps = int(kw.get('block', 256)), int(kw.get('batch', 64)), int(kw.get('steps', 3000))
sched, n_embd, n_layer = kw.get('sched', 'none'), int(kw.get('n_embd', 256)), int(kw.get('n_layer', 4))
dropout = float(kw.get('dropout', 0.1))
device = torch.device('cuda' if torch.cuda.is_available() else 'mps')


def solo_of(t):
    return re.search(r'^T:(.*)$', t, re.M).group(1) + ' / ' + re.search(r'^C:(.*)$', t, re.M).group(1)


ORIG = 'jazz_abc_xc1.txt' if '_xc' in data_file else 'jazz_abc_x1.txt' if '_x' in data_file else '../nbfull/E2_files/jazz_abc.txt'   # validation text, original keys
orig = open(ORIG).read().strip().split('\n\n')
solos = sorted(set(solo_of(t) for t in orig))
random.Random(42).shuffle(solos)
val_solos = set(solos[:len(solos) // 10])
tunes = open(data_file).read().strip().split('\n\n')
train_text = '\n\n'.join(t for t in tunes if solo_of(t) not in val_solos) + '\n\n'
val_text = '\n\n'.join(t for t in orig if solo_of(t) in val_solos) + '\n\n'     # original keys only
chars = sorted(set(open(ORIG).read()))
l2n = {c: i for i, c in enumerate(chars)}
train_data = torch.tensor([l2n[c] for c in train_text], dtype=torch.long)
val_data = torch.tensor([l2n[c] for c in val_text], dtype=torch.long)
print(name, data_file, kw, 'train chars', len(train_text), 'val chars', len(val_text), flush=True)


def get_batch(data, bs, T):
    ix = torch.randint(len(data) - T - 1, (bs,))
    return (torch.stack([data[i:i + T] for i in ix]).to(device),
            torch.stack([data[i + 1:i + T + 1] for i in ix]).to(device))


@torch.no_grad()
def est(model, data, T, n=20):
    model.eval()
    out = []
    for _ in range(n):
        x, y = get_batch(data, 64 * 256 // T, T)
        lg = model(x)
        out.append(F.cross_entropy(lg.view(-1, lg.shape[-1]), y.view(-1)).item())
    model.train()
    return float(np.mean(out))


torch.manual_seed(0)
model = MusicGPT(len(chars), block_size=block, n_embd=n_embd, n_layer=n_layer, dropout=dropout).to(device)
print('params', sum(p.numel() for p in model.parameters()), flush=True)
opt = torch.optim.Adam(model.parameters(), lr=1e-3)
sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=1e-4) if sched == 'cosine' else None
losses = dict(step=[], train=[], val=[], val256=[])
ckpts = {}
save = {200, 1000, steps // 2, steps} | set(range(500, steps + 1, max(500, steps // 6)))
t0 = time.time()
for step in range(1, steps + 1):
    x, y = get_batch(train_data, batch, block)
    lg = model(x)
    loss = F.cross_entropy(lg.view(-1, lg.shape[-1]), y.view(-1))
    opt.zero_grad()
    loss.backward()
    opt.step()
    if sch:
        sch.step()
    if step % 100 == 0 or step == 1:
        losses['step'].append(step)
        losses['train'].append(est(model, train_data, block))
        losses['val'].append(est(model, val_data, block))
        losses['val256'].append(est(model, val_data, 256) if block != 256 else losses['val'][-1])
        print(step, round(losses['train'][-1], 3), round(losses['val'][-1], 3), round(losses['val256'][-1], 3),
              '%.0fs' % (time.time() - t0), flush=True)
    if step in save:
        ckpts[step] = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
print('train time %.0fs' % (time.time() - t0), flush=True)
torch.save(dict(config=model.config, vocab=chars, checkpoints=ckpts, losses=losses), 'run_%s.pt' % name)
