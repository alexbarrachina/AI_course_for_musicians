import re,collections
NAT=dict(C=0,D=2,E=4,F=5,G=7,A=9,B=11); FIF=dict(F=-1,C=0,G=1,D=2,A=3,E=4,B=5)
MODE={'':0,'m':-3,'dor':-2,'mix':-1}
def sig(k):
    m=re.match(r'([A-G])([#b]?)(dor|mix|m|)$',k); assert m,k
    f=FIF[m[1]]+{'#':7,'b':-7,'':0}[m[2]]+MODE[m[3]]; assert -7<=f<=7,(k,f)
    d={l:0 for l in 'CDEFGAB'}
    for l in ('FCGDAEB'[:f] if f>0 else 'BEADGCF'[:-f]): d[l]=1 if f>0 else -1
    return d,f
TOK=re.compile(r'("[^"]*")|(\||\|\])|(\^\^|__|[_=^])?([A-Ga-g])([,\']*)([\d/]*)(-?)|.|\n')
def parse(t):
    L=t.split('\n'); k=L[7][2:]; s,f=sig(k); out=[];state={};plain=[]
    for m in TOK.finditer('\n'.join(L[8:])):
        if m[1]: out.append(m[1])
        elif m[2]: state={}; out.append('|')
        elif m[4]:
            key=(m[4],m[5]); U=m[4].upper()
            acc={'^':1,'_':-1,'=':0,'^^':2,'__':-2}[m[3]] if m[3] else state.get(key,s[U])
            state[key]=acc
            if not m[3]: plain.append(acc)
            o=(12 if m[4].islower() else 0)+12*(m[5].count("'")-m[5].count(','))
            out.append((60+NAT[U]+o+acc,m[6],m[7]))
        elif m[0].strip(): out.append(m[0])
    return L[:8],out,plain,f
for n in (1,12):
    B=open(f'data_b_{n}.txt').read(); C=open(f'data_c_{n}.txt').read()
    b=B.strip().split('\n\n'); c=C.strip().split('\n\n'); assert len(b)==len(c)
    bad=0; notes=0; pl=collections.Counter(); plb=collections.Counter(); keys=collections.Counter()
    for x,y in zip(b,c):
        hx,px,ax,_=parse(x); hy,py,ay,_=parse(y)
        bad+=(hx!=hy or px!=py); notes+=sum(isinstance(p,tuple) for p in py); pl.update(ay); plb.update(ax); keys[hy[7]]+=1
    print(n,'tunes',len(b),'different',bad,'notes',notes,'plain letters E2c',dict(pl),'E2b',dict(plb),'vocab',len(set(B)),len(set(C)),set(B)==set(C))
print(sorted(keys.items(),key=lambda x:-x[1]))
o=open('/Volumes/DADES/Deep/IA_course/AI_course_for_musicians/Transformers_music/E2b_teacher/jazz_abc_12keys.txt').read().split('\n'); B=open('data_b_12.txt').read().split('\n')
d=[(p,q) for p,q in zip(o,B) if p!=q]; print(len(d),'lines differ: E2b_teacher 12keys vs current E2b helper', collections.Counter(d).most_common(6))
H={}
exec(open('v1_h2.py').read().split('# ------------------------------------------------------------------ sheet music')[0].replace('from IPython.display import HTML, display',''),H)
print('old key parser wrong for:',[k for k in keys if H['abc_key_signature'](k[2:])!=sig(k[2:])[0]], [k for k in ['F#','C#','Cb','G#m','D#m','A#m','Abm','Ebm','Gb','F#dor','C#mix','F#mix','D#dor','Amin','Cmaj','Ddor','Gmix','Bb','F#m','C#m'] if H['abc_key_signature'](k)!=sig(k.replace('min','m').replace('maj',''))[0]])
c=open('data_c_1.txt').read().strip().split('\n\n'); print(c[0][:900])
