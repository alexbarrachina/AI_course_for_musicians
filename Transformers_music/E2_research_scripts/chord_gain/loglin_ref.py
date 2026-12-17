"""Reference for chord_swap.py: a log-linear model that knows pitch arithmetic (all pitches in semitones
above the tonic) predicts the pitch class of the next note from the last two notes and the current chord:
logit(y) = A[prev1, y] + B[prev2, y] + C[chord root, chord type, y].  Same gain measure as chord_swap.py."""
import math, numpy as np, torch, torch.nn.functional as F
import count_ref as R                       # reuses its events (train / val)

QUAL = {q: i for i, q in enumerate(['maj', 'min', 'dom', 'hdim', 'dim', 'sus', 'aug'])}
def tensors(ev, k=0):
    y = torch.tensor([e[0] for e in ev])
    a = torch.tensor([12 if e[1] is None else e[1] for e in ev])
    b = torch.tensor([12 if e[2] is None else e[2] for e in ev])
    c = torch.tensor([96 if e[3] is None else ((e[3][0] + k) % 12) * 8 + QUAL[e[3][1]] for e in ev])
    return y, a, b, c

def train(use_chord, steps=600):
    torch.manual_seed(0)
    P = [torch.zeros(13, 12, requires_grad=True), torch.zeros(13, 12, requires_grad=True), torch.zeros(97, 12, requires_grad=True)]
    opt = torch.optim.Adam(P, lr=0.05)
    y, a, b, c = tensors(R.train)
    for _ in range(steps):
        logit = P[0][a] + P[1][b] + (P[2][c] if use_chord else 0)
        loss = F.cross_entropy(logit, y) + 1e-4 * sum((p ** 2).sum() for p in P)
        opt.zero_grad(); loss.backward(); opt.step()
    def bits(ev, k=0):
        y, a, b, c = tensors(ev, k)
        with torch.no_grad():
            return F.cross_entropy(P[0][a] + P[1][b] + (P[2][c] if use_chord else 0), y).item() / math.log(2)
    return bits

plain, chord = train(False), train(True)
b0 = chord(R.val)
g = {k: chord(R.val, k) - b0 for k in range(1, 12)}
print(f'no chords {plain(R.val):.3f} bits/note, real chords {b0:.3f}: the chords are worth {plain(R.val) - b0:.3f} bits/note')
print('chords moved by k: ' + ' '.join(f'{k}:{v:+.3f}' for k, v in g.items()))
print(f'chord gain (mean over k) {np.mean(list(g.values())):.3f}   by a fourth {(g[5] + g[7]) / 2:.3f}')
