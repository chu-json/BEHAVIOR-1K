import json, glob, collections, math, sys
sys.path.insert(0,'.')
from ds import parse
from runs import data, V, RUNS, wilson, kind
eps=range(30)
FROZEN=RUNS[:6]
for name,rs in [('frozen6',FROZEN),('official3',RUNS[:3]),('stack_none3',RUNS[3:6]),('all8',RUNS)]:
    by=collections.defaultdict(lambda:[0,0])
    for r in rs:
        for i in eps:
            p=parse(V[i]); by['fam '+p['seq']][0]+=data[r][i]['success_once']; by['fam '+p['seq']][1]+=1
            by['prob '+V[i]['source_problem'][-9:]][0]+=data[r][i]['success_once']; by['prob '+V[i]['source_problem'][-9:]][1]+=1
            by['cube %.1f'%p['cube']][0]+=data[r][i]['success_once']; by['cube %.1f'%p['cube']][1]+=1
            by['all'][0]+=data[r][i]['success_once']; by['all'][1]+=1
    print('==',name)
    for k,(a,n) in sorted(by.items()): lo,hi=wilson(a,n); print(f'  {k}: {a}/{n}={a/n:.2f} [{lo:.2f},{hi:.2f}]')
# per-skill frozen only
agg=collections.defaultdict(lambda:[0,0])
for r in FROZEN:
    for i in eps:
        e=data[r][i]
        for g,o in zip(e['sub_goals'],e['sub_goal_success']): agg[kind(g)][0]+=o; agg[kind(g)][1]+=1
print('frozen per-skill', {k:(a,n,round(a/n,3)) for k,(a,n) in agg.items()})
# time used vs expert for successes
import statistics
ratio=[data[r][i]['episode_len']/data[r][i]['expert_episode_length'] for r in RUNS for i in eps if data[r][i]['success_once']]
print('success ep_len/expert median %.2f p90 %.2f max %.2f'%(statistics.median(ratio), sorted(ratio)[int(.9*len(ratio))], max(ratio)))
to=[data[r][i]['episode_len']/data[r][i]['expert_episode_length'] for r in RUNS for i in eps if not data[r][i]['success_once'] and not data[r][i]['collision']]
print('non-collision failures ep_len/expert', sorted(round(x,2) for x in to))
