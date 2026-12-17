import sys; sys.argv=['chord_swap.py']
from common import *
code=open('/private/tmp/claude-501/-Volumes-DADES-Deep-IA-course/ec7c6166-ef21-4a10-8637-a52b0cbd18d7/scratchpad/chord_swap.py').read().split("if __name__ ==")[0]
exec(code)
import functools
_clp=char_logprobs
for n,T in [('E2',256),('E2b',256),('E2c',256),('E2b',1024),('E2c',1024),('E2b_long',1024)]:
    def char_logprobs(model,texts,l2n,device,T_=T): return _clp(model,texts,l2n,device,T=T_,chunk=128 if T_==256 else 256,bs=96 if T_==256 else 16)
    path,key=CK[n]
    run=torch.load(path,map_location='cpu',weights_only=False)
    model=MusicGPT(**run['config']).to('mps').eval(); model.load_state_dict(run['checkpoints'][key]); l2n={c:i for i,c in enumerate(run['vocab'])}
    val=[t for t in (val_c if n=='E2c' else val_b) if set(t)<=set(l2n)]
    per_k={}
    for k in range(12):
        texts=[move_chords(t,k) for t in val]; notes=[]
        for t,lp in zip(texts,char_logprobs(model,texts,l2n,'mps')):
            pos,fresh=pitch_positions(t); tot,let=np.zeros(len(fresh)),np.zeros(len(fresh))
            for j,nn_,is_letter in pos:
                tot[nn_]-=lp[j]/math.log(2)
                if is_letter: let[nn_]-=lp[j]/math.log(2)
            notes.append((tot,let,np.array(fresh)))
        per_k[k]=notes
    s=summary(per_k)
    print(f"{n:9s} T={T:4d} {s['bits_per_note']:.2f} bits/note chord gain {s['gain_all']:.3f} [{s['ci'][0]:.3f},{s['ci'][1]:.3f}] fourth {s['gain_fourth']:.3f} ({s['n_choruses']} choruses {s['n_notes']} notes)",flush=True)
