"""Rebuild the dataset from the database and check, bar by bar, that every written note
parses back to the database pitch (standard ABC accidental rules); then check the 12 keys."""
import sys, collections, re
import jazz_abc as J
from abc_analyze import parse_notes, chord_info
DB = '../nbfull/wjazzd.db'
log = []
orig_bar, orig_rec = J.bar_to_abc, J.solo_to_records
cur = {}
def rec_records(mel, bts, key, min_notes=8, shift=0):
    cur['key'] = J.parse_key(key, shift)[0]
    return orig_rec(mel, bts, key, min_notes, shift)
def rec_bar(ev, ca, table, sig):
    txt = orig_bar(ev, ca, table, sig)
    log.append((cur['key'], ev, txt))
    return txt
J.bar_to_abc, J.solo_to_records = rec_bar, rec_records

def check(explicit, n_keys):
    J.EXPLICIT_ACCIDENTALS = explicit
    log.clear()
    recs = J.build_dataset(DB, n_keys=n_keys)
    good = notes = 0; errs = collections.Counter(); ex = []
    for key, ev, txt in log:
        want = [(s / 6, p) for s, e, p, to in ev if p is not None]
        _, got = parse_notes('X:1\nK:%s\n' % key + txt)
        got = [(float(t), m) for t, d, m, c in got if m is not None]
        notes += len(want)
        if want == got: good += 1
        else:
            for w, g in zip(want, got):
                if w != g: errs[g[1] - w[1]] += 1
            if len(ex) < 3: ex.append((key, txt, want[:6], got[:6]))
    print('explicit=%s keys=%d: bars %d, bars whose notes parse back to the database pitches %d, notes %d'
          % (explicit, n_keys, len(log), good, notes), dict(errs), ex)
    return recs

check(False, 1)
r1 = check(True, 1)
text = '\n\n'.join(r['abc'] for r in r1) + '\n'
print('rebuilt 1-key text == dataset_tester/jazz_abc_1keys.txt:', text == open('/Volumes/DADES/Deep/IA_course/Transformers_music/dataset_tester/jazz_abc_1keys.txt').read())
r12 = check(True, 12)
text = '\n\n'.join(r['abc'] for r in r12) + '\n'
print('rebuilt 12-key text == E2_teacher/jazz_abc_12keys.txt:', text == open('/Volumes/DADES/Deep/IA_course/Transformers_music/E2_teacher/jazz_abc_12keys.txt').read())

# transposition: each shifted chorus = the original chorus moved by `shift` (notes and chord roots)
base = {(r['melid'], r['chorus']): r for r in r12 if r['shift'] == 0}
ok_p = ok_c = n = 0; by_shift = collections.Counter(); bad_shift = collections.Counter()
for r in r12:
    if r['shift'] == 0: continue
    o = base[(r['melid'], r['chorus'])]
    _, no = parse_notes(o['abc']); _, ns = parse_notes(r['abc'])
    po = [(n_[0], n_[2] + r['shift']) for n_ in no if n_[2] is not None]
    ps = [(n_[0], n_[2]) for n_ in ns if n_[2] is not None]
    def roots(nl, sh):
        out = []
        for n_ in nl:
            if n_[2] is None: continue
            ci = chord_info(n_[3])
            out.append(None if ci is None else ((ci[0] + sh) % 12, ci[1]))
        return out
    co, cs = roots(no, r['shift']), roots(ns, 0)
    n += 1; ok_p += po == ps; ok_c += co == cs
    by_shift[r['shift']] += 1
    if po != ps or co != cs: bad_shift[r['shift']] += 1
print('shifted choruses %d: notes = original + shift in %d, chord roots = original + shift in %d' % (n, ok_p, ok_c))
print('bad by shift', dict(bad_shift))
