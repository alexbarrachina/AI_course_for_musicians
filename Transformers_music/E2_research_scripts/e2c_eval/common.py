import json, re, sys, random, math, html, numpy as np, torch, torch.nn as nn, torch.nn.functional as F
S='/private/tmp/claude-501/-Volumes-DADES-Deep-IA-course/47ccb2db-4f32-486c-b1f4-50ea80308cc3/scratchpad/e2c/'
P='/Volumes/DADES/Deep/IA_course/AI_course_for_musicians/Transformers_music/'
B='/private/tmp/claude-501/-Volumes-DADES-Deep-IA-course/fff8d217-f9ef-40ab-803e-501fbcf26b96/scratchpad/build/'
CK=dict(E2=(P+'E2_teacher/e2_jazz_gpt.pt',3000), E2b=(P+'E2b_teacher/e2b_jazz_gpt.pt','best'),
        E2b_long=(P+'E2b_teacher/e2b_jazz_gpt_6000steps.pt',6000), E2c=(S+'run_full/E2c_files/e2c_jazz_gpt.pt','best'))
cells=json.load(open(S+'E2c_draft.ipynb'))['cells']
def cell(p): return next(''.join(c['source']) for c in cells if ''.join(c['source']).startswith(p))
g={}
exec(cell('#@title Helper 2').replace('from IPython.display import HTML, display',''),g)
exec('import torch, torch.nn as nn, torch.nn.functional as F, math\n'+cell('class CausalSelfAttention'),g)
gen_src=cell('@torch.no_grad()\ndef generate')
device=torch.device('mps'); g['device']=device
def load(path,key):
    run=torch.load(path,map_location='cpu',weights_only=False)
    m=g['MusicGPT'](**run['config']).to(device); m.load_state_dict(run['checkpoints'][key]); m.eval()
    voc=run['vocab']
    env=dict(g,number2letter=dict(enumerate(voc)),encode=lambda s,l2n={c:i for i,c in enumerate(voc)}:[l2n[c] for c in s])
    exec('import torch, torch.nn.functional as F\n'+gen_src,env)
    return m,env['generate'],run
src=open(B+'make_ab3.py').read()
exec('def chord_tone_share'+src.split('def chord_tone_share')[1].split('def header_of')[0])
def solo_of(t): return re.search(r'^T:(.*)$',t,re.M).group(1)+' / '+re.search(r'^C:(.*)$',t,re.M).group(1)
def val_of(path):
    tunes=open(path).read().strip().split('\n\n'); solos=sorted(set(solo_of(t) for t in tunes)); random.Random(42).shuffle(solos)
    v=set(solos[:len(solos)//10]); return [t for t in tunes if solo_of(t) in v]
val_b,val_c=val_of(S+'data_b_1.txt'),val_of(S+'data_c_1.txt')
def header_of(t): return '\n'.join(t.split('\n')[:8])+'\n'
def real(ex,val): return next(t for t in val if f'\nT:{ex}\n' in t)
check_abc=g['check_abc']
