"""Do jazz_abc.txt (v1) and jazz_abc_1keys.txt (explicit accidentals) encode the same notes?"""
import sys, collections
from abc_analyze import parse_notes, chord_info
D = '/Volumes/DADES/Deep/IA_course/Transformers_music/dataset_tester/'
a = open(D + 'jazz_abc.txt').read().strip().split('\n\n')
b = open(D + 'jazz_abc_1keys.txt').read().strip().split('\n\n')
print(len(a), len(b))
same_p = same_t = same_c = 0; bad = []
nn = 0
for i, (x, y) in enumerate(zip(a, b)):
    hx, nx = parse_notes(x); hy, ny = parse_notes(y)
    px = [(n[0], n[2]) for n in nx if n[2] is not None]
    py = [(n[0], n[2]) for n in ny if n[2] is not None]
    nn += len(px)
    if px == py: same_p += 1
    else: bad.append(i)
    cx = [n[3] for n in nx if n[2] is not None]; cy = [n[3] for n in ny if n[2] is not None]
    same_c += cx == cy
print('choruses with identical (onset, pitch) lists:', same_p, '/', len(a), ' notes', nn)
print('choruses with identical chord under every note:', same_c, '/', len(a))
for i in bad[:3]:
    hx, nx = parse_notes(a[i]); hy, ny = parse_notes(b[i])
    px = [(float(n[0]), n[2]) for n in nx if n[2] is not None]; py = [(float(n[0]), n[2]) for n in ny if n[2] is not None]
    k = next(j for j in range(min(len(px), len(py))) if px[j] != py[j]) if px[:len(py)] != py[:len(px)] else min(len(px), len(py))
    print(i, a[i].split('\n')[1], len(px), len(py), px[k-2:k+3], py[k-2:k+3])
