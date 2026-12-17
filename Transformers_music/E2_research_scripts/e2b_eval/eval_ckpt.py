"""Same numbers as the comparison page, for any checkpoint: python eval_ckpt.py CKPT KEY [CKPT KEY ...]"""
import sys, numpy as np, torch
args = sys.argv[1:]
S = '/private/tmp/claude-501/-Volumes-DADES-Deep-IA-course/fff8d217-f9ef-40ab-803e-501fbcf26b96/scratchpad/'
sys.argv = ['make_ab.py', 'E2b_executed.ipynb', S + 'run_full/E2b_files/e2b_jazz_gpt.pt',
            '/Volumes/DADES/Deep/IA_course/AI_course_for_musicians/Transformers_music/E2_teacher/e2_jazz_gpt.pt',
            S + 'run_full/E2b_files/jazz_abc.txt', '/dev/null']
src = open('make_ab.py').read()
exec(src.split('sections = []')[0])          # models, helpers, prompts
for path, key in zip(args[::2], args[1::2]):
    key = int(key) if key.isdigit() else key
    m, gen, run = load(path, key)
    out = []
    for name, prompt, real in [prompts[1], prompts[4], prompts[0]]:
        rows = []
        for seed in range(100, 120):
            torch.manual_seed(seed); t = gen(m, prompt, temperature=0.8); c = check_abc(t)
            rows.append((c['n_bars'], c['bar_ok'], c['finished'], chord_tone_share(t)))
        out.append(f"{name[:12]:12s} bars ok {100*np.mean([r[1] for r in rows]):3.0f}% · finished {100*np.mean([r[2] for r in rows]):3.0f}% · "
                   f"median {int(np.median([r[0] for r in rows])):2d} bars · chord tones {100*np.nanmean([r[3] for r in rows]):3.0f}%")
    print(f'== {path.split("/")[-1]} [{key}] (best step {run["losses"].get("best_step")})'); print('\n'.join(out), flush=True)
