import sys
ev=open(sys.argv[1]).read(); sys.argv=['x']+sys.argv[2:]
exec(ev[:ev.index('# ------------------------------------------------ teacher forcing')])
exec(ev[ev.index('@torch.no_grad()\ndef melody_bits'):ev.index('rng = random.Random(1)')])
g=ev[ev.index('@torch.no_grad()\ndef guess'):ev.index('P = [guess')]; exec(g)
exec(ev[ev.index('@torch.no_grad()\ndef sample'):ev.index('rows = []')])
print('--- full validation loss (all validation tunes, no randomness)')
txt='\n\n'.join(add_control(t) for t in val)+'\n\n'; ids=torch.tensor(encode(txt))
isctl=np.zeros(len(txt),bool)
for m in re.finditer(r'~(\d+) ',txt): isctl[m.start(1):m.end()]=True
ismel=np.zeros(len(txt),bool)
for m in re.finditer(r'~\d+ ([^|]*\|)',txt): ismel[m.start(1):m.end(1)]=True
for k in (100,'best',500,1500):
    model.load_state_dict(run['checkpoints'][k]); L=[]
    with torch.no_grad():
        for b in range(0,(len(ids)-1)//256-1,16):
            st=[s*256 for s in range(b,min(b+16,(len(ids)-1)//256-1))]
            x=torch.stack([ids[s:s+512] for s in st]); lp=F.log_softmax(model(x.to(device)).float(),-1).cpu()
            for r,s in enumerate(st):
                for p in range(256,511): L.append((s+p+1,-float(lp[r,p,ids[s+p+1]])))
    A=np.array([l for _,l in L]); P_=np.array([p for p,_ in L]); print(k,'all',A.mean().round(4),'| the number',A[isctl[P_]].mean().round(3),'| melody',A[ismel[P_]].mean().round(4),'| rest',A[~isctl[P_]&~ismel[P_]].mean().round(4))
print('--- information the number gives (bits per bar): melody alone (number summed out) minus melody with the true number; ceiling = cost of the number')
for k in (100,'best',1500):
    model.load_state_dict(run['checkpoints'][k]); sv=[];co=[]
    for before,n,prev,mel,bass,kind,head in bars:
        pr=guess(before); mb=[melody_bits(before,m,mel) for m in range(17)]
        sv.append(-math.log2(sum(pr[m]*2**-mb[m] for m in range(17)))-mb[n]); co.append(-math.log2(pr[n]))
    print(k,'gives',round(np.mean(sv),2),'of',round(np.mean(co),2))
model.load_state_dict(run['checkpoints'][1500]); model.eval()
def cnt(before,m): return note_counts(before+'~0 '+m+'|')[-1]
print('--- step 1500: what each request gives (share of samples)')
for q in (1,2,6,8,10,11,12,15,16,20):
    got=[]; 
    for bi,(before,*_) in enumerate(bars):
        torch.manual_seed(bi); got+=[cnt(before,m) for m in sample([before+f'~{q} ']*8) if m is not None]
    c=pd.Series(got); print(q,'mean',round(c.mean(),1),{f'{a}-{b}':f'{100*c.between(a,b).mean():.0f}%' for a,b in ((0,1),(2,3),(4,5),(6,8),(9,11),(12,14),(15,20))})
print('--- guidance (no training): logits(ref) + w*(logits(asked)-logits(ref)); ref = the number the model would write itself')
@torch.no_grad()
def guided(pa,pr_,w,T=0.8,mx=60):
    ids=[encode(p)[-440:] for p in pa]; idr=[encode(p)[-440:] for p in pr_]; out=['']*len(ids); done=[None]*len(ids)
    for _ in range(mx):
        al=ids+idr; n=max(map(len,al)); x=torch.zeros(len(al),min(512,-(-n//128)*128),dtype=torch.long)
        for r,s in enumerate(al): x[r,:len(s)]=torch.tensor(s)
        lg=F.log_softmax(model(x.to(device))[torch.arange(len(al)),torch.tensor([len(s)-1 for s in al])].float().cpu(),-1); N=len(ids)
        z=(lg[N:]+w*(lg[:N]-lg[N:]))/T
        new=torch.multinomial(F.softmax(z,-1),1)[:,0].tolist()
        for r,kk in enumerate(new):
            if done[r] is not None: continue
            ch=number2letter[kk]
            if ch=='|': done[r]=True
            elif ch in '\n&': done[r]=False
            else: out[r]+=ch; ids[r].append(kk); idr[r].append(kk)
        if None not in done: break
    return [o if d else None for o,d in zip(out,done)]
for w in (1,2,3):
    R=[]
    for bi,(before,n,prev,mel,bass,kind,head) in enumerate(bars):
        rf=int(np.argmax(guess(before))); pa=[before+f'~{q} ' for q in (2,4,6,8) for _ in range(4)]; torch.manual_seed(bi)
        for j,m in enumerate(guided(pa,[before+f'~{rf} ']*16,w)):
            q=(2,4,6,8)[j//4]
            if m is None: continue
            ok=right_length(bass,m,split_abc(head)[0]['K']); R.append((q,cnt(before,m),ok,fit_score(bass,m,head) if ok else np.nan))
    R=np.array(R,float); print('w',w,'mean obtained for 2,4,6,8:',[round(R[R[:,0]==q,1].mean(),1) for q in (2,4,6,8)],'within 1:',round(100*(abs(R[:,0]-R[:,1])<=1).mean()),'% right length',round(100*R[:,2].mean()),'% fit',round(np.nanmean(R[:,3]),1))
