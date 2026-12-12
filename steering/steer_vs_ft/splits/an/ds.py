import json, re, collections, sys
ABBR={'pnp_table_block':'TB','pnp_block_table':'BT','pnp_block_block':'BB','pnp_table_table':'TT','reorient':'RE','rotate':'RO','flip':'FL'}
def parse(e):
    facts=re.findall(r'\(([^()]*)\)', e['init_state'])
    on={}; table=set()
    for f in facts:
        p=f.split()
        if p[0]=='on' and len(p)==3: on[p[1]]=p[2]
        if p[0]=='on_table': table.add(p[1])
    blocks=set(on)|table
    def h(b):
        n=1
        while b in on: b=on[b]; n+=1
        return n
    maxh=max(h(b) for b in blocks)
    g=e['pddl_goal']
    gpreds=re.findall(r'\((on|on_table|clear|ori_of) ', g)
    top=len(re.findall(r'^\s*\((?!and)', g, re.M))
    gblocks=set(re.findall(r'block_\w+', g))
    steps=[s for s in e['steps'] if s[0] not in ('init','done')]
    seq=[ABBR.get(s[0],s[0]) for s in steps]
    # goal tower already partially built in init?
    return dict(nblocks=len(blocks), ngoal=len(gblocks), ngoalpred=top, nsteps=len(steps), seq=','.join(seq), init_maxh=maxh,
                n_init_stacked=len(on), cube=round(e['cube_scale']*100,1), blocks=blocks, gblocks=gblocks, on=on)
def hist(vals, title):
    c=collections.Counter(vals); n=len(vals)
    print(f'\n{title}'); 
    for k in sorted(c): print(f'  {k}: {c[k]} ({100*c[k]/n:.1f}%)')
if __name__=='__main__':
    for name in ['val','test']:
        d=json.load(open(f'{name}.json')); P=[parse(e) for e in d]
        print('=====',name, 'episodes',len(d),'problems',len(set(e['source_problem'] for e in d)),'frames',sum(e['length'] for e in d))
        for k in ['nblocks','ngoal','ngoalpred','nsteps','init_maxh','n_init_stacked','cube']:
            hist([p[k] for p in P],k)
        c=collections.Counter(p['seq'] for p in P); print('\nseq families:'); [print(f'  {k}: {v}') for k,v in c.most_common()]
        allb=collections.Counter(b for p in P for b in p['blocks']); print('\nblock pool', sorted(allb))
        sk=collections.Counter(s for p in P for s in p['seq'].split(',') if s); print('skill mix',sk, sum(sk.values()))
        import statistics; print('ep len s median', statistics.median(e['length'] for e in d)/25)
