"""Standalone training experiments with the E2b notebook's own code.
usage: python train_exp.py NAME BLOCK BATCH STEPS SAVE_STEPS(comma) [RESUME_CKPT] [KEYS=12]"""
import sys, json, re, random, time, os, math, numpy as np, torch, torch.nn as nn, torch.nn.functional as F
name, block, batch, steps, saves = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]), [int(s) for s in sys.argv[5].split(',')]
resume = sys.argv[6] if len(sys.argv) > 6 and sys.argv[6] != '-' else None
keys = int(sys.argv[7]) if len(sys.argv) > 7 else 12
cells = json.load(open('E2b_executed.ipynb'))['cells']
cs = lambda p: next(''.join(c['source']) for c in cells if ''.join(c['source']).startswith(p))
device = torch.device('mps')
D = '../run_full/E2b_files/'
tunes = open(D + 'jazz_abc.txt').read().strip().split('\n\n')
tunes12 = open(D + 'jazz_abc_12keys.txt').read().strip().split('\n\n')
def solo_of(t): return re.search(r'^T:(.*)$', t, re.M).group(1) + ' / ' + re.search(r'^C:(.*)$', t, re.M).group(1)
solos = sorted(set(solo_of(t) for t in tunes)); random.Random(42).shuffle(solos); val_solos = set(solos[:len(solos)//10])
train_text = '\n\n'.join(t for t in (tunes12 if keys == 12 else tunes) if solo_of(t) not in val_solos) + '\n\n'
val_text = '\n\n'.join(t for t in tunes if solo_of(t) in val_solos) + '\n\n'
uniquecharacters = sorted(set('\n\n'.join(tunes12)))
l2n = {c: i for i, c in enumerate(uniquecharacters)}
train_data = torch.tensor([l2n[c] for c in train_text]); val_data = torch.tensor([l2n[c] for c in val_text])
g = dict(torch=torch, nn=nn, F=F, math=math, np=np, device=device, train_data=train_data, val_data=val_data)
g['decode'] = lambda ids: ''.join(uniquecharacters[int(i)] for i in ids)
exec(cs('class CausalSelfAttention'), g); exec(cs('def get_batch'), g)
model = g['MusicGPT'](len(uniquecharacters), block, 256, 4, 4, 0.1).to(device)
start = 0; losses = dict(step=[], train=[], val=[], best_step=None); ckpts = {}
if resume:
    r = torch.load(resume, map_location='cpu', weights_only=False)
    model.load_state_dict(r['checkpoints'][max(k for k in r['checkpoints'] if k != 'best')])
    start = max(k for k in r['checkpoints'] if k != 'best'); losses = r['losses']; ckpts = dict(r['checkpoints'])
torch.manual_seed(0 if not resume else 1)
opt = torch.optim.Adam(model.parameters(), lr=1e-3)
t0 = time.time()
cp = lambda: {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
for step in range(start + 1, steps + 1):
    x, y = g['get_batch'](train_data, batch, block)
    loss = F.cross_entropy(model(x).view(-1, len(uniquecharacters)), y.view(-1))
    opt.zero_grad(); loss.backward(); opt.step()
    if step % 100 == 0:
        losses['step'].append(step)
        losses['train'].append(g['estimate_loss'](model, train_data, batch_size=max(16, 16 * 1024 // block)))
        losses['val'].append(g['estimate_loss'](model, val_data, batch_size=max(16, 16 * 1024 // block)))
        if losses['val'][-1] <= min(losses['val']): ckpts['best'] = cp(); losses['best_step'] = step
        print(step, f"{losses['train'][-1]:.3f} {losses['val'][-1]:.3f} {time.time()-t0:.0f}s", flush=True)
    if step in saves:
        ckpts[step] = cp()
        torch.save(dict(config=model.config, vocab=uniquecharacters, checkpoints=ckpts, losses=losses), f'../exp_{name}.pt')
print('done', name, 'best', losses['best_step'], min(losses['val']), f'{time.time()-t0:.0f}s')
