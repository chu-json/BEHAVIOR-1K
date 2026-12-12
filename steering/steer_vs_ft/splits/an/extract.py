import pandas as pd, pyarrow.parquet as pq, glob, json, re, sys
root, out = sys.argv[1], sys.argv[2]
cols = ['episode_index','frame_index','action.high_level_action','action.high_level_args','pddl_goal','source_problem','instance_id','observation.state.cube_scale','observation.state.high_level_state','observation.state.table_height_delta','observation.state.profile_id']
rows = {}
for f in sorted(glob.glob(root+'/data/*/*.parquet')):
    t = pq.read_table(f, columns=cols).to_pandas()
    for ep, g in t.groupby('episode_index'):
        g = g.sort_values('frame_index')
        hl = g['action.high_level_action'].astype(str).values
        args = g['action.high_level_args'].astype(str).values
        steps = []
        prev = None
        for a, b in zip(hl, args):
            if (a, b) != prev:
                steps.append((a, b)); prev = (a, b)
        r = rows.setdefault(int(ep), dict(episode_index=int(ep), steps=[], length=0))
        # merge across file boundaries
        if r['steps'] and steps and tuple(r['steps'][-1]) == steps[0]: steps = steps[1:]
        r['steps'] += [list(s) for s in steps]
        r['length'] += len(g)
        if 'pddl_goal' not in r:
            first = g.iloc[0]
            r.update(pddl_goal=str(first['pddl_goal']), source_problem=str(first['source_problem']), instance_id=int(first['instance_id']),
                     cube_scale=float(first['observation.state.cube_scale']), table_dz=float(first['observation.state.table_height_delta']),
                     profile=int(first['observation.state.profile_id']), init_state=str(first['observation.state.high_level_state']))
json.dump([rows[k] for k in sorted(rows)], open(out,'w'))
print(len(rows))
