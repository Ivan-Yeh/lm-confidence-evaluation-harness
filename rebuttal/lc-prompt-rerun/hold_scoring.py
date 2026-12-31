"""Pauses work that depends on the LC judge prompt: moves waiting judge chunks (and LC rewrites of the calibration jobs) from the queue to hold/.
Answer generation, clustering and grading carry on. `hold_scoring.py release` puts everything back. Test chunks (name starts with 0-test) pass."""
import os,sys,time,pickle
R='/hdd/ivny/lc_prompt_v2'; H=R+'/hold'
def held(m,f,p):
    if f.startswith('0-test'): return False
    if 'gpt' in m: return f[:2] in('1-','2-','4-')   # rewrites built on the LC map
    return pickle.load(open(p,'rb'))['sampling'].get('n',1)<20   # 20 samples = answering questions; fewer = judging
if sys.argv[1:]==['release']:
    n=0
    for m in os.listdir(H):
        for f in os.listdir(f'{H}/{m}'): os.replace(f'{H}/{m}/{f}',f'{R}/q/{m}/{f}'); n+=1
    print('released',n); sys.exit()
ok=set()
while True:
    n=0
    for m in os.listdir(R+'/q'):
        os.makedirs(f'{H}/{m}',exist_ok=True)
        for f in sorted(os.listdir(f'{R}/q/{m}'),reverse=True):   # from the back, away from the servers
            if f[0]=='.' or f in ok: continue
            p=f'{R}/q/{m}/{f}'
            try:
                if held(m,f,p): os.replace(p,f'{H}/{m}/{f}'); n+=1
                else: ok.add(f)
            except FileNotFoundError: pass
    if n: print(time.strftime('[%H:%M:%S]'),'held',n,{m:len(os.listdir(f'{H}/{m}')) for m in os.listdir(H)},flush=True)
    time.sleep(3)
