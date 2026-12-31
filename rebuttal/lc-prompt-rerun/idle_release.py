"""Stops our own model servers on labs 1-3 that have had nothing to do for 2 min (4 min for the last server of a model), so no GPU is held idle.
Also moves a GPU to any model that has a backlog but no server.
sched.py then reloads that GPU with whichever model has a backlog, or leaves it free. lab1-0 is skipped: it shares its GPU with the grouping model."""
import subprocess,os,time,json
R='/hdd/ivny/lc_prompt_v2'; K=os.environ['SSHDIR']
C=r'''cd %s/srv; now=$(date +%%s); for s in %s-*; do [ -f $s/ready ] && [ ! -f $s/stop ] && kill -0 $(cat $s/pid) 2>/dev/null && echo "$s $(cat $s/ready) $(ls $s/inbox | wc -l) $((now-$(stat -c %%Y $s/log)))"; done; true'''
LD=r'''cd %s/srv; for s in %s-*; do [ ! -f $s/ready ] && [ -f $s/pid ] && kill -0 $(cat $s/pid) 2>/dev/null && echo $s; done; true'''   # still loading
L0=r'''cd ~/lc_prompt_v2/srv; for s in lab0-*; do [ -f $s/ready ] && kill -0 $(cat $s/pid) 2>/dev/null && echo "$s $(cat $s/ready) 0 0"; done; true'''
moved=0
def on(h,c):
    a=['bash','-c',c] if h=='lab2' else [f'{K}/{ {"lab0":"l0","lab1":"l1","lab3":"l3"}[h]}',c]
    try: return subprocess.run(a,capture_output=True,text=True,timeout=60,stdin=subprocess.DEVNULL).stdout
    except subprocess.TimeoutExpired: return ''
while subprocess.run(['pgrep','-u','ivan','-f',r'^\S*python -u rebuttal/lc-prompt-rerun/sched.py'],capture_output=True).returncode==0:
    X=[l.split() for h in ['lab1','lab2','lab3'] for l in on(h,C%(R,h)).splitlines()]
    for s,m,q,i in sorted(X,key=lambda x:-int(x[3])):
        same=sum(x[1]==m for x in X); w=len([f for f in os.listdir(f'{R}/q/{m}') if f[0]!='.'])
        if s!='lab1-0' and q=='0' and w==0 and int(i)>(120 if same>1 else 240):
            on(s[:4],f'[ -z "$(ls {R}/srv/{s}/inbox)" ] && touch {R}/srv/{s}/stop'); print(time.strftime('[%m-%d %H:%M:%S]'),f'released {s} ({m}, idle {i}s)',flush=True); X=[x for x in X if x[0]!=s]
    # balance: a model with a backlog but no server at all (labs 0-3) gets one from the model with the smallest backlog per server
    Q={m:len([f for f in os.listdir(f'{R}/q/{m}') if f[0]!='.']) for m in os.listdir(f'{R}/q')}; Y=X+[l.split() for l in on('lab0',L0).splitlines()]
    loading=sum(1 for h in ['lab1','lab2','lab3'] for _ in on(h,LD%(R,h)).split())
    n=lambda m:sum(y[1]==m for y in Y); json.dump({y[0]:y[1] for y in Y},open(f'{R}/srv/serving.tmp','w')); os.replace(f'{R}/srv/serving.tmp',f'{R}/srv/serving.json')
    # keep backlog per server even: move one GPU at a time, lab 0 first, never a model's last server
    k=max(Q,key=lambda m:Q[m]/(n(m)+.1)); c=[y for y in Y if y[0]!='lab1-0' and y[1]!=k and n(y[1])>1]
    if c and Q[k]>=6 and not loading and time.time()-moved>120:
        y=min(c,key=lambda y:(Q[y[1]]/n(y[1]),y[0]))
        if Q[k]/(n(k)+1)>1.5*Q[y[1]]/(n(y[1])-1):
            on(y[0][:4],f'touch {"~/lc_prompt_v2" if y[0][:4]=="lab0" else R}/srv/{y[0]}/stop'); moved=time.time(); print(time.strftime('[%m-%d %H:%M:%S]'),f'moving {y[0]} from {y[1]} to {k}; waiting {Q}',flush=True)
    time.sleep(20)
