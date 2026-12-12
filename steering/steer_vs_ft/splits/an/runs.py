import json, glob, collections, math, sys
sys.path.insert(0,'.')
from ds import parse
R='/home/behavior/ext/toyblocks/runs/'
RUNS=['gateA_official','gateA_official_r2','gateA_official_r3','gateA_none','gateA_none_r2','gateA_none_r3','clean_guide','clean_gt']
val=json.load(open('val.json')); V={e['episode_index']:e for e in val}
def wilson(k,n,z=1.96):
    if n==0: return (float('nan'),)*2
    p=k/n; d=1+z*z/n; c=p+z*z/(2*n); h=z*math.sqrt(p*(1-p)/n+z*z/(4*n*n)); return ((c-h)/d,(c+h)/d)
def kind(sg):
    if sg.startswith('pick'): return 'pick'
    if sg.startswith('place') and sg.endswith('workspace_table'): return 'place_table'
    if sg.startswith('place'): return 'place_block'
    return sg.split()[0]
data={}
for r in RUNS:
    f=glob.glob(R+r+'/**/seed_1/*/eval_episodes.json',recursive=True); assert len(f)==1,(r,f)
    data[r]={e['source_dataset_episode_idx']:e for e in json.load(open(f[0]))}
    assert sorted(data[r])==list(range(30)), r
eps=list(range(30))
# ---------- Q2 table
print('Q2 episodes')
fam={}
for i in eps:
    p=parse(V[i]); fam[i]=p['seq']
    succ=sum(data[r][i]['success_once'] for r in RUNS)
    g=V[i]['pddl_goal']; import re
    tower=re.findall(r'\(on (block_\w+) (block_\w+)\)',g); bottom=re.findall(r'\(on_table (block_\w+)',g)[0]
    top=tower[-1][0] if tower else None
    # stack order bottom->top
    order=[bottom]; 
    on={a:b for a,b in tower}; inv={b:a for a,b in tower}
    while order[-1] in inv: order.append(inv[order[-1]])
    steps=[s for s in V[i]['steps'] if s[0] not in ('init','done')]
    sdesc=[]
    for s in steps:
        a=json.loads(s[1]) if s[1] else []
        sdesc.append(f"{s[0].replace('pnp_','')}({a[1].replace('block_','')}->{a[2].replace('block_','').replace('workspace_table','T')})" if len(a)>2 else s[0])
    print(f"{i}|{V[i]['source_problem'][-9:]}|{'/'.join(b.replace('block_','') for b in order)}|{p['nblocks']}|{p['n_init_stacked']}|{p['nsteps']}|{p['seq']}|{' '.join(sdesc)}|{V[i]['length']}|{p['cube']}|{succ}/8")
# ---------- overall per run
print('\nper run')
for r in RUNS:
    E=data[r].values(); s=sum(e['success_once'] for e in E); c=sum(e['collision'] for e in E)
    print(r, s, c, sum((not e['success_once']) and (not e['collision']) for e in E))
# ---------- per-skill & position
agg=collections.defaultdict(lambda:[0,0]); pos=collections.defaultdict(lambda:[0,0]); posk=collections.defaultdict(lambda:[0,0])
fail=collections.Counter(); bylen=collections.defaultdict(lambda:[0,0]); byfam=collections.defaultdict(lambda:[0,0])
pershape=collections.defaultdict(lambda:[0,0])
stepwise=[]  # for compounding
reached_pos=collections.defaultdict(lambda:[0,0])
for r in RUNS:
    for i in eps:
        e=data[r][i]; sg=e['sub_goals']; ok=e['sub_goal_success']
        for j,(g,o) in enumerate(zip(sg,ok)):
            k=kind(g); agg[k][0]+=o; agg[k][1]+=1; pos[j][0]+=o; pos[j][1]+=1
            pnp=j//2; posk[(pnp,k)][0]+=o; posk[(pnp,k)][1]+=1
        n=parse(V[i])['nsteps']; bylen[n][0]+=e['success_once']; bylen[n][1]+=1
        byfam[fam[i]][0]+=e['success_once']; byfam[fam[i]][1]+=1
        # failure category
        if e['success_once']: cat='success'
        else:
            bad=[j for j,o in enumerate(ok) if not o]
            if not sg: cat='no_subgoal'
            elif not bad: cat='all_subgoals_ok_but_goal_fail' + ('+collision' if e['collision'] else '')
            else:
                j=bad[0]; k=kind(sg[j]); cat=('collision@' if e['collision'] else 'timeout@')+k
        fail[cat]+=1
print('\nper-skill (all 8 runs pooled)')
for k,(a,n) in sorted(agg.items()): lo,hi=wilson(a,n); print(f'  {k}: {a}/{n} = {a/n:.3f} [{lo:.2f},{hi:.2f}]')
print('\nper sub-goal position'); [print(f'  {j}: {a}/{n} = {a/n:.3f}') for j,(a,n) in sorted(pos.items())]
print('\nper pnp-step index x kind'); [print(f'  step{j} {k}: {a}/{n} = {a/n:.3f}') for (j,k),(a,n) in sorted(posk.items())]
print('\nsuccess by #HL steps'); [print(f'  {k}: {a}/{n} = {a/n:.3f} {wilson(a,n)}') for k,(a,n) in sorted(bylen.items())]
print('\nsuccess by family'); [print(f'  {k}: {a}/{n} = {a/n:.3f} [{wilson(a,n)[0]:.2f},{wilson(a,n)[1]:.2f}] (eps={n//8})') for k,(a,n) in sorted(byfam.items(), key=lambda x:-x[1][1])]
print('\nfailure categories', fail.most_common())
# compounding: predicted P(success) per episode = prod over expected sub-goals of per-kind rate
rate={k:a/n for k,(a,n) in agg.items()}
pred=0; obs=0
pl=collections.defaultdict(lambda:[0,0,0])
for i in eps:
    steps=[s for s in V[i]['steps'] if s[0] not in ('init','done')]
    p=1
    for s in steps:
        p*=rate['pick']; p*= rate['place_table'] if s[0] in ('pnp_block_table','pnp_table_table') else rate['place_block']
    o=sum(data[r][i]['success_once'] for r in RUNS)/8
    pred+=p; obs+=o; n=len(steps); pl[n][0]+=p; pl[n][1]+=o; pl[n][2]+=1
print(f'\ncompounding: mean predicted {pred/30:.3f} observed {obs/30:.3f}')
for n,(p,o,c) in sorted(pl.items()): print(f'  nsteps={n}: pred {p/c:.3f} obs {o/c:.3f} (eps {c})')
# gate failures: all sub-goals ok but not success
for r in RUNS:
    for i in eps:
        e=data[r][i]
        if not e['success_once'] and all(e['sub_goal_success']) and e['sub_goals']:
            print('GATEFAIL', r, i, e['collision'], len(e['sub_goals']), 2*parse(V[i])['nsteps'], e['episode_len'], e['expert_episode_length'], e['partial_progress'])
# per-episode consistency
print('\nper-episode successes /8 histogram', collections.Counter(sum(data[r][i]['success_once'] for r in RUNS) for i in eps))
json.dump({'fam':fam}, open('fam.json','w'))
