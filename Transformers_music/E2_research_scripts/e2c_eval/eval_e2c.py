from common import *
names=sys.argv[1:]
prompts=[('Blue Train',header_of(real('Blue Train',val_b))),('Blues for E2',g['make_prompt']()),('Ornithology',header_of(real('Ornithology',val_b)))]
print('real val chord tones: std %.1f%%  explicit %.1f%%'%(100*np.nanmean([chord_tone_share(t) for t in val_b]),100*np.nanmean([chord_tone_share(t) for t in val_c])))
for n in names:
    m,gen,run=load(*CK[n]); print('==',n,CK[n][1],'best step',run['losses'].get('best_step'),flush=True)
    for name,pr in prompts:
        R=[];first=0;acc=[]
        for seed in range(100,120):
            torch.manual_seed(seed); t=gen(m,pr,temperature=0.8); c=check_abc(t)
            R.append((c['bar_ok'],c['finished'],c['n_bars'],chord_tone_share(t),c['errors']))
        R=np.array(R,float)
        print(f'{name:14s} bars ok {100*R[:,0].mean():3.0f}% finished {100*R[:,1].mean():3.0f}% median {np.median(R[:,2]):.0f} bars, chord tones {100*np.nanmean(R[:,3]):.0f}% (sd {100*np.nanstd(R[:,3]):.0f}), errors {R[:,4].sum():.0f}',flush=True)
