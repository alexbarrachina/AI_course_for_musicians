"""Does the model use the chord symbols when it predicts the notes?

Teacher forcing on real validation choruses (original keys): we score how likely the model finds the
*real* notes, once with the real chord symbols and once with every chord moved by k semitones
(same quality, same progression, just in another key than the melody).
  gain_k = log p(real notes | real chords) - log p(real notes | chords moved by k), in bits per note.
A model that ignores the chords has gain 0 for every k. Only the pitch characters of the notes
(accidental, letter, octave marks) are scored, never durations, rests, bar lines or the chords.

usage: python chord_swap.py RUN.pt[:step] [...]"""
import sys, json, re, random, math
import numpy as np
import torch, torch.nn as nn, torch.nn.functional as F

DEV = '/private/tmp/claude-501/-Users-alexbarrachina--claude-spares-spare-B45n9H/47ccb2db-4f32-486c-b1f4-50ea80308cc3/scratchpad/dev'
NB = '/Volumes/DADES/Deep/IA_course/AI_course_for_musicians/Transformers_music/E2_music_GPT_jazz.ipynb'
nb = json.load(open(NB))
exec('\n'.join(''.join(c['source']) for c in nb['cells']
               if c['cell_type'] == 'code' and 'class MusicGPT' in ''.join(c['source'])))

STD = DEV + '/../nbfull/E2_files/jazz_abc.txt'      # key-signature notation, chords only on changes
XC = DEV + '/jazz_abc_xc1.txt'                       # accidental on every note, chord in every bar
FLAT = ['C', 'Db', 'D', 'Eb', 'E', 'F', 'Gb', 'G', 'Ab', 'A', 'Bb', 'B']
NAT = dict(C=0, D=2, E=4, F=5, G=7, A=9, B=11)
TOK = re.compile(r'(?P<chord>"[^"\n]*")|(?P<pitch>(?:\^\^|__|[_=^])?[A-Ga-g][,\']*)|(?P<other>.)', re.S)


def solo_of(t):
    return re.search(r'^T:(.*)$', t, re.M).group(1) + ' / ' + re.search(r'^C:(.*)$', t, re.M).group(1)


def val_choruses(path):
    tunes = open(path).read().strip().split('\n\n')
    solos = sorted(set(solo_of(t) for t in tunes))
    random.Random(42).shuffle(solos)
    val = set(solos[:len(solos) // 10])
    return [t for t in tunes if solo_of(t) in val]


def pc(name):
    return (NAT[name[0]] + {'#': 1, 'b': -1, '': 0}[name[1:]]) % 12


def move_chords(abc, k):
    """every chord symbol k semitones up (k=0: only respelled with flats, as for the other k)"""
    i = abc.index('\nK:')
    i = abc.index('\n', i + 1) + 1
    def rep(m):
        mm = re.match(r'([A-G][#b]?)([^/]*)(?:/([A-G][#b]?))?$', m.group(0)[1:-1])
        if not mm:
            return m.group(0)                                  # N.C.
        s = FLAT[(pc(mm.group(1)) + k) % 12] + mm.group(2)
        if mm.group(3):
            s += '/' + FLAT[(pc(mm.group(3)) + k) % 12]
        return '"' + s + '"'
    return abc[:i] + re.sub(r'"[^"\n]*"', rep, abc[i:])


def pitch_positions(abc):
    """[(char index, note number, is_letter)] for the pitch characters of the body, plus for every note
    whether it is the first note after a chord change."""
    i = abc.index('\nK:')
    i = abc.index('\n', i + 1) + 1
    out, after_change, note, chord, prev_chord, fresh = [], [], 0, None, None, False
    for m in TOK.finditer(abc, i):
        if m.group('chord'):
            chord = m.group('chord')
            if chord != prev_chord:
                fresh = True
            prev_chord = chord
        elif m.group('pitch'):
            for j in range(m.start(), m.end()):
                out.append((j, note, abc[j].isalpha()))
            after_change.append(fresh)
            fresh = False
            note += 1
    return out, after_change


@torch.no_grad()
def char_logprobs(model, texts, l2n, device, T=256, chunk=128, bs=96):
    """log p of every character given (at most T) preceding characters; each scored position has
    at least min(position, T - chunk) characters of context."""
    jobs = []                                                   # (text id, window start, first, last target)
    for ti, t in enumerate(texts):
        for c in range(1, len(t), chunk):
            s = max(0, c + chunk - 1 - T)
            jobs.append((ti, s, c, min(c + chunk, len(t))))
    out = [np.full(len(t), np.nan) for t in texts]
    for b in range(0, len(jobs), bs):
        batch = jobs[b:b + bs]
        x = torch.zeros(len(batch), T, dtype=torch.long)
        for r, (ti, s, c, e) in enumerate(batch):
            ids = [l2n[ch] for ch in texts[ti][s:s + T]]
            x[r, :len(ids)] = torch.tensor(ids)
        lp = F.log_softmax(model(x.to(device)).float(), -1).cpu().numpy()
        for r, (ti, s, c, e) in enumerate(batch):
            t = texts[ti]
            for p in range(c, e):                               # target character p, predicted at p-1
                out[ti][p] = lp[r, p - 1 - s, l2n[t[p]]]
    return out


def evaluate(path_step, device='mps', shifts=range(12), texts=None):
    path, step = (path_step.split(':') + [None])[:2]
    run = torch.load(path, map_location='cpu', weights_only=False)
    ck = run['checkpoints']
    step = int(step) if step else max(ck)
    model = MusicGPT(**run['config']).to(device).eval()
    model.load_state_dict(ck[step])
    l2n = {c: i for i, c in enumerate(run['vocab'])}
    fmt = 'xc' if _is_xc(path) else 'std'
    if texts is None:
        texts = val_choruses(XC if fmt == 'xc' else STD)
    val = [t for t in texts if set(t) <= set(l2n)]
    per_k = {}
    for k in shifts:
        texts = [move_chords(t, k) for t in val]
        lps = char_logprobs(model, texts, l2n, device)
        notes = []                                              # per chorus: bits per note (all, letter, accidental)
        for t, lp in zip(texts, lps):
            pos, fresh = pitch_positions(t)
            n_notes = len(fresh)
            tot, let = np.zeros(n_notes), np.zeros(n_notes)
            for j, n, is_letter in pos:
                tot[n] -= lp[j] / math.log(2)
                if is_letter:
                    let[n] -= lp[j] / math.log(2)
            notes.append((tot, let, np.array(fresh)))
        per_k[k] = notes
    return fmt, step, per_k


def _is_xc(path):
    return '_xc' in path or 'nbv2' in path


def summary(per_k, n_boot=1000):
    base = per_k[0]
    rows = {}
    for k in per_k:
        if k == 0:
            continue
        g = [b[0] - s[0] for b, s in zip(base, per_k[k])]     # per note: bits lost when chords are moved (negative of gain)
        rows[k] = -np.mean(np.concatenate(g))
    others = [k for k in per_k if k]
    gains = np.array([np.mean(np.concatenate([-(b[0] - per_k[k][i][0]) for i, b in enumerate(base)])) for k in others])
    # bootstrap over choruses for the mean gain over all k != 0
    rng = np.random.default_rng(0)
    per_chorus = np.array([np.mean([np.mean(per_k[k][i][0] - b[0]) for k in others]) for i, b in enumerate(base)])
    w = np.array([len(b[0]) for b in base])
    boot = [np.average(per_chorus[ix], weights=w[ix]) for ix in (rng.integers(0, len(base), len(base)) for _ in range(n_boot))]
    fresh_gain = np.mean(np.concatenate([np.mean([per_k[k][i][0] - b[0] for k in others], 0)[b[2]] for i, b in enumerate(base)]))
    rest_gain = np.mean(np.concatenate([np.mean([per_k[k][i][0] - b[0] for k in others], 0)[~b[2]] for i, b in enumerate(base)]))
    letter_gain = np.mean(np.concatenate([np.mean([per_k[k][i][1] - b[1] for k in others], 0) for i, b in enumerate(base)]))
    bits0 = np.mean(np.concatenate([b[0] for b in base]))
    return dict(bits_per_note=bits0, gain_all=float(np.mean(gains)), ci=(np.percentile(boot, 2.5), np.percentile(boot, 97.5)),
                gain_fourth=float(np.mean([rows[5], rows[7]])), gain_after_change=fresh_gain, gain_other=rest_gain,
                letter_share=letter_gain / np.mean(gains), n_choruses=len(base), n_notes=int(sum(w)))


if __name__ == '__main__':
    res = {}
    for a in sys.argv[1:]:
        fmt, step, per_k = evaluate(a)
        s = summary(per_k)
        res[a] = dict(fmt=fmt, step=step, **{k: (v if not isinstance(v, tuple) else list(v)) for k, v in s.items()})
        print(f"{a.split('/')[-1]:28s} {fmt:3s} step {step:5d}  {s['bits_per_note']:.2f} bits/note  "
              f"chord gain {s['gain_all']:.3f} [{s['ci'][0]:.3f}, {s['ci'][1]:.3f}]  fourth {s['gain_fourth']:.3f}  "
              f"after change {s['gain_after_change']:.3f} other {s['gain_other']:.3f}  letters {s['letter_share']:.0%}  "
              f"({s['n_choruses']} choruses, {s['n_notes']} notes)", flush=True)
    json.dump(res, open(sys.argv[0].replace('.py', '_last.json'), 'w'), indent=1, default=float)
