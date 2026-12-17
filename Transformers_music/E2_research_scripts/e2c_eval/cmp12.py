import json,sys,re,collections,bisect
src=open('check_c.py').read().split('for n in (1,12)')[0]; exec(src)
DEV='/private/tmp/claude-501/-Users-alexbarrachina--claude-spares-spare-B45n9H/47ccb2db-4f32-486c-b1f4-50ea80308cc3/scratchpad/dev'; sys.path.insert(0,DEV)
sys.argv=['x',DEV]
code=open('../jsc/cmp_arr.py').read().split("arr, played =")[0]+"\n"+'def intended'+open('../jsc/cmp_arr.py').read().split('def intended')[1].split('res = collections')[0]
exec(code)
def melody(t):
    out=[];tie=None
    for q in parse(t)[1]:
        if isinstance(q,tuple):
            if tie==q[0]: pass
            else: out.append(q[0])
            tie=q[0] if q[2] else None
    return out
c=open('data_c_12.txt').read().strip().split('\n\n')
R={'raw':collections.Counter(),'pb':collections.Counter()}; ex={}; badch=collections.Counter()
for v in R:
    r=R[v]; k=0
    for i in range(6):
        for line in open(f'out_{v}_{i}.txt'):
            o=json.loads(line); t=c[k]; k+=1
            want=melody(t); mel=[p for p,_ in o['t'][0]]
            r['tunes']+=1; r['warn']+=o['w']; r['exact']+=want==mel; r['notes']+=len(want)
            if len(want)!=len(mel): r['len']+=1
            else:
                r['wrong']+=sum(a!=b for a,b in zip(want,mel))
            times,chords=chord_at(t)
            ev=collections.defaultdict(list)
            for p,s in o['t'][-1]: ev[s].append(p)
            for s,ps in ev.items():
                if len(ps)<3: continue
                j=bisect.bisect_right(times,s*8+1e-6)-1
                m=re.match(r'([A-G][#b]?)([^/]*)',chords[j] if j>=0 else '')
                if not m: continue
                q=m.group(2); rel={(p-pc_of(m.group(1)))%12 for p in ps}; ok=intended(q)
                sev=ok&{9,10,11} if q not in ('','m','sus4','dim','aug','+') else set()
                r['chords']+=1; w=bool(rel-ok); r['ch_wrong']+=w; r['ch_thin']+=bool(sev and not rel&sev)
                if w and v=='pb': badch[chords[j]]+=1
    assert k==len(c)
    print(v,dict(r),f"wrong notes {100*r['wrong']/r['notes']:.3f}% ; chords wrong {100*r['ch_wrong']/r['chords']:.3f}% ; missing 6th/7th {100*r['ch_thin']/r['chords']:.3f}%")
print(badch.most_common(10))
