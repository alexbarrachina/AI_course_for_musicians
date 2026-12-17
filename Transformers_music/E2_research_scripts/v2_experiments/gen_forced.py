"""Generate a solo over given changes: the chord of every bar is written by us at each bar line,
and the model may not write chord symbols itself.  usage: python gen_forced.py RUN.pt[:step] N= T= out= prog=blues"""
import sys, json, re, math
import torch, torch.nn as nn, torch.nn.functional as F
NB = '/Volumes/DADES/Deep/IA_course/Transformers_music/E2_music_GPT_jazz.ipynb'
nb = json.load(open(NB))
exec('\n'.join(''.join(c['source']) for c in nb['cells'] if c['cell_type'] == 'code' and 'class MusicGPT' in ''.join(c['source'])))

PROGS = {'blues': 'Bb7 Eb7 Bb7 Bb7 Eb7 Eb7 Bb7 G7 Cm7 F7 Bb7 F7',
         'rhythm': 'Bb6 G7 Cm7 F7 Bb6 G7 Cm7 F7 Fm7 Bb7 Eb6 Ab7 Dm7 G7 Cm7 F7'}
CLASS = 'X:1\nT:Blues for E2\nC:Charlie Parker (as)\nR:bebop, swing\nM:4/4\nL:1/8\nQ:1/4=200\nK:Bb\n'

@torch.no_grad()
def generate_over(model, prompt, chords, chars, temperature=0.9, choruses=1, max_chars=3000):
    l2n = {c: i for i, c in enumerate(chars)}
    quote = l2n['"']
    seq = [c for _ in range(choruses) for c in chords]
    out = prompt + '"%s"' % seq[0]
    bar = 0
    model.eval()
    for _ in range(max_chars):
        idx = torch.tensor([[l2n[c] for c in out[-model.block_size:]]])
        logits = model(idx)[0, -1] / temperature
        logits[quote] = -float('inf')                 # chords are ours
        ch = chars[torch.multinomial(F.softmax(logits, -1), 1).item()]
        if ch == ']' or (ch == '\n' and out.endswith('\n')) or ch == 'X':
            continue
        out += ch
        if ch == '|':
            bar += 1
            if bar == len(seq):
                return out + ']'
            out += ('\n' if bar % 4 == 0 else '') + '"%s"' % seq[bar]
    return out

if __name__ == '__main__':
    path = sys.argv[1]; step = None
    if ':' in path:
        path, step = path.split(':'); step = int(step)
    kw = dict(a.split('=') for a in sys.argv[2:])
    run = torch.load(path, map_location='cpu', weights_only=False)
    model = MusicGPT(**run['config'])
    model.load_state_dict(run['checkpoints'][step or max(run['checkpoints'])])
    torch.manual_seed(0)
    chords = PROGS[kw.get('prog', 'blues')].split()
    gens = [generate_over(model, CLASS, chords, run['vocab'], float(kw.get('T', 0.9))) for _ in range(int(kw.get('N', 30)))]
    json.dump(dict(gens=gens, kw=kw), open(kw['out'], 'w'))
    print(gens[0])
