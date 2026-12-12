"""Build the period report page (claude.ai artifact) from the run results. Re-run after each queue to refresh.

  .venv/bin/python make_report.py  -> ../report/steer_vs_ft_log.html
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import analyze as A  # noqa: E402

OUT = Path(__file__).resolve().parent.parent / "report" / "steer_vs_ft_log.html"
CLEAN = [f"ep_{i:06d}" for i in range(30)]

CSS = """
:root{--bg:#f6f7f9;--panel:#fff;--ink:#18202b;--ink-2:#4a5566;--muted:#7a8596;--line:#dde2ea;--accent:#1f6f8b;--accent-soft:#d7ebf2;--base:#b4563a;--base-soft:#f4dfd7;--good:#2c7a4b;--good-soft:#dcefe3;--warn:#a66a00;--warn-soft:#f6e8cc;--bad:#b3261e;--bad-soft:#f6dcda;--sans:"Instrument Sans","Segoe UI",system-ui,sans-serif;--mono:"JetBrains Mono",ui-monospace,Menlo,monospace}
@media (prefers-color-scheme:dark){:root:not([data-theme="light"]){--bg:#12161c;--panel:#1a2029;--ink:#e8edf4;--ink-2:#b3bdcb;--muted:#8592a4;--line:#2c3542;--accent:#5fb3d0;--accent-soft:#1d3a46;--base:#e0896d;--base-soft:#43281f;--good:#5cc28a;--good-soft:#1c3a29;--warn:#e0a640;--warn-soft:#3d2f14;--bad:#f07a70;--bad-soft:#43201d;color-scheme:dark}}
:root[data-theme="dark"]{--bg:#12161c;--panel:#1a2029;--ink:#e8edf4;--ink-2:#b3bdcb;--muted:#8592a4;--line:#2c3542;--accent:#5fb3d0;--accent-soft:#1d3a46;--base:#e0896d;--base-soft:#43281f;--good:#5cc28a;--good-soft:#1c3a29;--warn:#e0a640;--warn-soft:#3d2f14;--bad:#f07a70;--bad-soft:#43201d;color-scheme:dark}
*{box-sizing:border-box;min-width:0}
body{background:var(--bg);color:var(--ink);font-family:var(--sans);font-size:16px;line-height:1.55;margin:0;overflow-x:clip}
.wrap{max-width:1000px;margin:0 auto;padding-block:40px 80px;padding-left:max(16px,env(safe-area-inset-left,0px));padding-right:max(16px,env(safe-area-inset-right,0px));display:grid;gap:64px}
h1{font-size:clamp(30px,5vw,44px);line-height:1.1;margin:0;text-wrap:balance;letter-spacing:-0.01em}
h2{font-size:25px;line-height:1.2;margin:0;text-wrap:balance}
h3{font-size:15px;margin:0}
p{margin:0;max-width:68ch;color:var(--ink-2)}
p b,li b{color:var(--ink)}
.eyebrow{font-family:var(--mono);font-size:12px;color:var(--muted)}
header,section{display:grid;gap:18px}
.sec-head{display:grid;gap:6px}
.num{font-family:var(--mono);color:var(--accent);font-size:13px;font-weight:600}
.panel{background:var(--panel);border:1px solid var(--line);border-radius:10px;padding:20px;display:grid;gap:14px}
.takeaway{border-left:3px solid var(--accent);padding:4px 0 4px 14px;color:var(--ink);font-weight:500;max-width:70ch}
.takeaway.warn{border-left-color:var(--warn)}
.bars{display:grid;gap:10px}
.bar,.axis{display:grid;grid-template-columns:minmax(0,240px) minmax(0,1fr) 92px;gap:12px;align-items:center;font-variant-numeric:tabular-nums}
.bar .name{font-size:14px;line-height:1.3}.bar .name small{display:block;color:var(--muted);font-size:12px}
.track{position:relative;height:18px;background:var(--bg);border-radius:4px;border:1px solid var(--line)}
.fill{position:absolute;inset:0 auto 0 0;border-radius:3px;background:var(--accent)}
.fill.ref{background:var(--muted)}.fill.pert{background:var(--base)}.fill.steer{background:var(--good)}
.ci{position:absolute;top:7px;height:2px;background:var(--ink);opacity:.45}
.bar .val{font-family:var(--mono);font-size:13px;text-align:right}
.axis .ticks{position:relative;height:16px;font-family:var(--mono);font-size:11px;color:var(--muted)}
.axis .ticks span{position:absolute;transform:translateX(-50%)}.axis .ticks span:first-child{transform:none}.axis .ticks span:last-child{transform:translateX(-100%)}
.timeline{display:grid;grid-template-columns:repeat(auto-fit,minmax(130px,1fr));border-top:2px solid var(--line);margin-top:10px}
.timeline div{padding:12px 12px 0 0;position:relative}
.timeline div::before{content:"";position:absolute;top:-7px;left:0;width:12px;height:12px;border-radius:50%;background:var(--accent);border:2px solid var(--bg)}
.timeline .date{font-family:var(--mono);font-size:12px;color:var(--muted)}.timeline .what{font-size:14px;font-weight:600;line-height:1.35}
.cols{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:16px}
@media (max-width:760px){.cols{grid-template-columns:minmax(0,1fr)}}
@media (max-width:640px){.bar,.axis{grid-template-columns:minmax(0,110px) minmax(0,1fr) 72px}.dotrow{grid-template-columns:minmax(0,1fr) 52px}.dotrow .dots{grid-column:1/-1;grid-row:2}}
.tag{display:inline-block;font-family:var(--mono);font-size:11px;padding:1px 7px;border-radius:999px;margin-right:6px;white-space:nowrap}
.tag.ok{background:var(--good-soft);color:var(--good)}.tag.part{background:var(--warn-soft);color:var(--warn)}.tag.no{background:var(--bad-soft);color:var(--bad)}.tag.wait{background:var(--accent-soft);color:var(--accent)}
.scroll{overflow-x:auto}
table{border-collapse:collapse;width:100%;font-size:14px;font-variant-numeric:tabular-nums}
th,td{text-align:left;padding:9px 10px;border-bottom:1px solid var(--line);vertical-align:top}
th{font-size:12px;color:var(--muted);font-weight:600}
td.n{font-family:var(--mono);white-space:nowrap}
.dots{display:inline-flex;gap:3px;flex-wrap:wrap;vertical-align:middle}
.dots i{width:11px;height:11px;border-radius:50%;border:1.5px solid var(--muted);display:block}
.dots i.y{background:var(--good);border-color:var(--good)}
.dots i.c{border-color:var(--bad);background:var(--bad-soft)}
.dots i.na{border-style:dotted;opacity:.35}
.dotrow{display:grid;grid-template-columns:minmax(0,200px) minmax(0,1fr) 52px;gap:12px;align-items:center;font-size:14px}
.dotrow .val{font-family:var(--mono);font-size:13px;text-align:right}
.legend{font-size:13px;color:var(--muted)}
.ladder{display:grid}
.rung{display:grid;grid-template-columns:120px minmax(0,1fr) minmax(0,190px);gap:14px;padding:12px 0;border-bottom:1px solid var(--line);align-items:start}
.rung:last-child{border-bottom:0}.rung .v{font-family:var(--mono);font-weight:600;color:var(--accent);font-size:13px}.rung .res{font-family:var(--mono);font-size:13px;text-align:right}
@media (max-width:640px){.rung{grid-template-columns:minmax(0,1fr)}.rung .res{text-align:left}}
.status ul{margin:0;padding:0}
.status li{list-style:none;display:grid;grid-template-columns:110px minmax(0,1fr);gap:12px;padding:10px 0;border-bottom:1px solid var(--line);color:var(--ink-2)}
.status li:last-child{border-bottom:0}
ul.plain{margin:0;padding-left:20px;display:grid;gap:6px;color:var(--ink-2);max-width:70ch}
code{font-family:var(--mono);font-size:13px}
"""


def load(run):
    try:
        return A.load(run)
    except Exception:
        return {}


def ok(r):
    return bool(r.get("success_once"))


def dots(recs, keys):
    out = []
    for k in keys:
        r = recs.get(k)
        if r is None:
            out.append('<i class="na"></i>')
        else:
            out.append('<i class="y"></i>' if ok(r) else ('<i class="c"></i>' if r.get("collision") else "<i></i>"))
    return '<span class="dots">' + "".join(out) + "</span>"


def dotrow(label, recs, keys):
    n = sum(k in recs for k in keys)
    s = sum(ok(recs[k]) for k in keys if k in recs)
    return f'<div class="dotrow"><div>{label}</div>{dots(recs, keys)}<div class="val">{s}/{n}</div></div>'


def bar(label, sub, recs, cls):
    n = len(recs)
    if not n:
        return (f'<div class="bar"><div class="name">{label}<small>{sub}</small></div><div class="track"></div>'
                f'<div class="val">running</div></div>')
    k = sum(ok(r) for r in recs.values())
    lo, hi = A.wilson(k, n)
    return (f'<div class="bar"><div class="name">{label}<small>{sub}</small></div><div class="track">'
            f'<div class="fill {cls}" style="width:{100 * k / n:.1f}%"></div>'
            f'<div class="ci" style="left:{100 * lo:.1f}%;width:{100 * (hi - lo):.1f}%"></div></div>'
            f'<div class="val">{k}/{n} · {100 * k / n:.0f}%</div></div>')


def paired(a, b):
    keys = sorted(set(a) & set(b))
    if not keys:
        return None
    up = sum(ok(b[k]) and not ok(a[k]) for k in keys)
    dn = sum(ok(a[k]) and not ok(b[k]) for k in keys)
    return len(keys), up, dn, A.sign_test(up, dn)


def ptxt(a, b):
    r = paired(a, b)
    if r is None:
        return "–"
    n, up, dn, p = r
    return f"+{up} / −{dn} of {n}, p = {p:.2f}"


def coll(recs):
    return f"{sum(bool(r.get('collision')) for r in recs.values())}/{len(recs)}" if recs else "–"


def main():
    R = {k: load(k) for k in ["gateA_official", "gateA_none", "g2_ontop_none", "g2_adj_none", "g2_adj_none_r2",
                              "g2_tow_none", "g2_tow_none_r2", "clean_guide", "clean_gt", "g2_adj_guide", "g2_adj_gt",
                              "g2_tow_guide", "g2_tow_gt", "g2_ontop_prot", "gateA_official_r2", "gateA_none_r2",
                              "gateA_official_r3", "gateA_none_r3", "g2_adj_none_r2x"]}
    adj_none = R["g2_adj_none"]
    adj_keys = sorted(set(adj_none) | set(R["g2_adj_guide"]) | set(R["g2_adj_gt"]))
    tow_keys = sorted(set(R["g2_tow_none"]) | set(R["g2_tow_guide"]) | set(R["g2_tow_gt"]))
    ab = []
    if Path(A.RUNS / "g2_ontop_prot" / "abstain.jsonl").exists():
        ab = [json.loads(x) for x in open(A.RUNS / "g2_ontop_prot" / "abstain.jsonl")]

    rows_steer = []
    for fam, base, arms in [("Clean", R["gateA_none"], [("guidance", R["clean_guide"]), ("guidance + trajopt", R["clean_gt"])]),
                            ("Adjacent 5 mm", adj_none, [("guidance", R["g2_adj_guide"]), ("guidance + trajopt", R["g2_adj_gt"])]),
                            ("Tower on path", R["g2_tow_none"], [("guidance", R["g2_tow_guide"]), ("guidance + trajopt", R["g2_tow_gt"])])]:
        for name, rec in arms:
            k = sum(ok(r) for r in rec.values())
            rows_steer.append(f"<tr><td>{fam}</td><td>{name}</td><td class='n'>{sum(ok(r) for r in base.values())}/{len(base)}</td>"
                              f"<td class='n'>{(str(k) + '/' + str(len(rec))) if rec else 'queued'}</td>"
                              f"<td class='n'>{coll(base)} → {coll(rec)}</td><td class='n'>{ptxt(base, rec) if rec else ''}</td></tr>")

    html = f"""<title>Steer vs Fine-Tune Log</title>
<meta name="claude:viewport-fit-sides" content="cover">
<meta name="claude:search" content="Research log comparing inference-time steering and fine-tuning for a block-stacking robot policy in simulation. Shows success rates with confidence intervals, one-dot-per-episode grids, paired tests, and a status list. Lab notebook style report with charts and tables.">
<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=Instrument+Sans:wght@400;500;600;700&family=JetBrains+Mono:wght@400;600&display=swap">
<style>
/* VOICE work. IDEA lab notebook, same family as Radio Fine-Tune Log. PICTURE headline success bars with CIs.
   COLOUR template tokens. TYPE Instrument Sans + JetBrains Mono. LAYOUT one reading column, chapters in time order. */
{CSS}
</style>
<div class="wrap">
<header>
  <div class="eyebrow">ToyBlocks + ManiFlow-TB · Dec 11 – 12, 2026 · new project, follows "Steerable Policy Log"</div>
  <h1>When is steering enough? First baselines on a cluttered block world</h1>
  <p>New question from the mentor proposal: for a robot policy facing a changed scene, when does an inference-time fix (steering) suffice, and when do we need to retrain it? We moved to Ai2's ToyBlocks simulator with its released ManiFlow-TB policy, built a steering stack, a perturbed-scene generator and a permission switch, and ran the first baselines. Steering results are coming in from the overnight queue and fill in below as they land.</p>
  <div class="timeline">
    <div><div class="date">Dec 11</div><div class="what">Platform chosen, installed, FK checked</div></div>
    <div><div class="date">Dec 11</div><div class="what">Steering stack + perturbed scenes</div></div>
    <div><div class="date">Dec 11</div><div class="what">Permission switch: planner check</div></div>
    <div><div class="date">Dec 12 04:15</div><div class="what">Clean gate passed: 24/30</div></div>
    <div><div class="date">Dec 12 05:00</div><div class="what">Frozen policy on perturbed scenes</div></div>
    <div><div class="date">Dec 12</div><div class="what">Steering arms (running)</div></div>
  </div>
</header>

<section>
  <div class="sec-head"><div class="num">The headline</div>
  <h2>Clean baseline holds; perturbed scenes are being rerun</h2>
  <p><b>Success</b> = all goal blocks placed, gripper open, and no other block knocked (moved more than 2 cm or 15°). Black line = 95% interval. Same episodes across rows of a family.</p></div>
  <div class="panel"><div class="bars">
    {bar("Clean, official pipeline", "released model, oracle planner", R["gateA_official"], "ref")}
    {bar("Clean, our stack, steering off", "same 30 episodes", R["gateA_none"], "ref")}
    {bar("Clean + guidance", "cost gradient in the sampler", R["clean_guide"], "steer")}
    {bar("Block placed on the target", "planner moves it first", R["g2_ontop_none"], "pert")}
    {bar("Neighbour 5 mm from target", "steering off", adj_none, "pert")}
    {bar("Neighbour 5 mm + guidance", "", R["g2_adj_guide"], "steer")}
    {bar("Tower on transport path", "steering off", R["g2_tow_none"], "pert")}
    {bar("Tower + guidance", "", R["g2_tow_guide"], "steer")}
  </div>
  <div class="axis"><div></div><div class="ticks"><span style="left:0%">0%</span><span style="left:25%">25%</span><span style="left:50%">50%</span><span style="left:75%">75%</span><span style="left:100%">100%</span></div><div></div></div>
  <p class="legend">Grey = clean scenes. Orange = perturbed, steering off. Green = steered. "running" = queued tonight.</p></div>
  <p class="takeaway">Clean scenes: steering cuts knocks (6 → 2 of 30) but not failures. Perturbed scenes: the first run was invalid (see Correction); the rerun fills in here.</p>
</section>

<section>
  <div class="sec-head"><div class="num">Chapter 1 · Dec 11</div>
  <h2>Why ToyBlocks, and what "intervention level" means here</h2>
  <p>We needed a simulator with a strong released policy, a planner for expert data, and clutter we control. ToyBlocks (Isaac Lab, Franka FR3 + Robotiq gripper, 4–10 blocks per scene) has all three: the ManiFlow-TB policy (322M params, flow matching, 54–59% whole-task success in its model card), an FF + cuRobo expert, and a dataset of scene setups we can edit. A symbolic oracle tells the policy which block to pick or place next, so we test the low-level policy, not language understanding.</p></div>
  <div class="panel ladder">
    <div class="rung"><div class="v">goal / object</div><div>Tell the policy which block and where (heatmap channel the policy already takes).</div><div class="res">built in (oracle)</div></div>
    <div class="rung"><div class="v">regions to avoid</div><div>Mark blocks as protected; a cost penalises the predicted arm and carried block entering them.</div><div class="res">built</div></div>
    <div class="rung"><div class="v">trajectory opt.</div><div>Gradient guidance inside the 12-step sampler, and/or optimise the chunk after sampling.</div><div class="res">built, running</div></div>
    <div class="rung"><div class="v">re-sequencing</div><div>Planner moves a blocker out of the way first (hierarchy).</div><div class="res">built in (oracle)</div></div>
    <div class="rung"><div class="v">abstain</div><div>If the blocker may not be moved and there is no route: stop and ask.</div><div class="res">built</div></div>
    <div class="rung"><div class="v">fine-tune</div><div>Expert demos on the perturbed scenes, then train the policy.</div><div class="res">recipe written</div></div>
  </div>
  <p class="legend">No best-of-N sampling anywhere (not steering). Collision checker: differentiable forward kinematics of the arm as spheres, blocks as boxes; it matches recorded link poses to 4 µm and flags penetration on only 0.17% of 15.5k expert frames (0% beyond 5 mm).</p>
</section>

<section>
  <div class="sec-head"><div class="num">Chapter 2 · Dec 12 04:15</div>
  <h2>Clean baseline: gate passed, and a lesson about noise</h2>
  <p>The proposal's first gate: at least 24 of 30 clean episodes. The released policy through the official pipeline scored <b>24/30</b>. All five collision failures happened while placing a block, four of them stacking onto another block, so "clean" failures are already contact problems in clutter.</p>
  <p>Our steering stack with steering turned off scored <b>19/30</b> on the same episodes. We checked that the server returns bit-identical actions to the official one for the same input and seed, and found no client difference. The simulator's GPU physics is not deterministic (repeat runs agree on 82–97 of 128 episodes in the model card), and two more repeats of each settled it: official 24, 20, 22 and our stack 19, 20, 22. Repeat runs of the same episodes disagree on 6 to 13 of 30.</p></div>
  <div class="panel">
    {dotrow("Official pipeline", R["gateA_official"], CLEAN)}
    {dotrow("Our stack, steering off", R["gateA_none"], CLEAN)}
    {dotrow("Official, repeat 2", R["gateA_official_r2"], CLEAN)}
    {dotrow("Our stack, repeat 2", R["gateA_none_r2"], CLEAN)}
    {dotrow("Official, repeat 3", R["gateA_official_r3"], CLEAN)}
    {dotrow("Our stack, repeat 3", R["gateA_none_r3"], CLEAN)}
    {dotrow("Our stack + guidance", R["clean_guide"], CLEAN)}
    {dotrow("Our stack + guidance + trajopt", R["clean_gt"], CLEAN)}
    <p class="legend">One dot per episode, same order in every row. Green = success, red ring = knocked a block, empty = other failure (mostly time-outs), faint = not run yet. Paired: {ptxt(R["gateA_official"], R["gateA_none"])}.</p>
  </div>
  <p class="takeaway warn">Every comparison below is made inside our stack (same code on both sides), and we report run-to-run noise next to each effect.</p>
</section>

<section>
  <div class="sec-head"><div class="num">Correction · Dec 12 11:40</div>
  <h2>The first perturbed results were artifacts of my scene generator</h2>
  <p>Many perturbed "collisions" ended at step 1 to 4, before the robot could touch anything. The inserted blocks were badly placed: some were taken from under another block (which then fell), adjacent neighbours were offset along the world axis while copying the target's rotation (so the two blocks overlapped), and blocks on lowered tables were treated as absent. The simulator pushed the blocks apart at spawn and ToyBlocks scored it as a knock.</p>
  <p>A new geometric check (no overlapping footprints, every raised block supported) passes all 120 original scenes and flags exactly the bad ones: it contains all 22 early knocks and none of its passed scenes had one. Every perturbed run from the first generator is archived as invalid and is being rerun with the fixed generator; the numbers below are from the rerun.</p></div>
  <p class="takeaway warn">Lesson: check that a perturbed scene is physically valid at spawn before reading any policy number off it.</p>
</section>

<section>
  <div class="sec-head"><div class="num">Chapter 3 · Dec 12</div>
  <h2>Three kinds of controlled clutter</h2>
  <p>We edit the scene before each episode, keeping everything else identical: <b>on top</b> puts a block on the target block; <b>adjacent</b> places a block 5 mm from the target's side; <b>tower</b> stacks two blocks in the middle of the path from pick to place. The planner's symbolic state is rewritten to match, so it can plan around the change.</p></div>
  <div class="panel scroll"><table>
    <thead><tr><th>Scene</th><th>Success</th><th>Knocked a block</th><th>vs clean, same episodes</th><th>Where it fails</th></tr></thead>
    <tbody>
      <tr><td>Clean</td><td class="n">{sum(ok(r) for r in R["gateA_none"].values())}/{len(R["gateA_none"])}</td><td class="n">{coll(R["gateA_none"])}</td><td class="n">–</td><td>placing onto a stack</td></tr>
      <tr><td>On top (planner moves it)</td><td class="n">{sum(ok(r) for r in R["g2_ontop_none"].values())}/{len(R["g2_ontop_none"])}</td><td class="n">{coll(R["g2_ontop_none"])}</td><td class="n">{ptxt(R["gateA_none"], R["g2_ontop_none"])}</td><td>rerun</td></tr>
      <tr><td>Adjacent 5 mm</td><td class="n">{sum(ok(r) for r in adj_none.values())}/{len(adj_none)}</td><td class="n">{coll(adj_none)}</td><td class="n">{ptxt(R["gateA_none"], adj_none)}</td><td>rerun</td></tr>
      <tr><td>Tower on path</td><td class="n">{(str(sum(ok(r) for r in R["g2_tow_none"].values())) + "/" + str(len(R["g2_tow_none"]))) if R["g2_tow_none"] else "queued"}</td><td class="n">{coll(R["g2_tow_none"])}</td><td class="n">{ptxt(R["gateA_none"], R["g2_tow_none"])}</td><td>rerun</td></tr>
    </tbody></table>
    <p class="legend">Adjacent covers only episodes where the neighbour fits on the table; tower only where pick and place are far enough apart.</p></div>
  <div class="panel">
    <h3>Adjacent 5 mm: one dot per episode</h3>
    {dotrow("Steering off", adj_none, adj_keys)}
    {dotrow("Guidance", R["g2_adj_guide"], adj_keys)}
    {dotrow("Guidance + trajopt", R["g2_adj_gt"], adj_keys)}
  </div>
  <p class="takeaway">On clean scenes the checker does predict which episodes end in a knock (per-episode AUC 0.79–0.97 across three runs). Whether it still does in the adjacent and tower scenes is the open question for the rerun.</p>
</section>

<section>
  <div class="sec-head"><div class="num">Chapter 4 · Dec 11–12</div>
  <h2>The permission switch: movable vs protected blocker</h2>
  <p>Same layouts, one rule changed. If the blocker on the target is <b>movable</b>, the planner moves it first. If it is <b>protected</b>, the planner cannot see it as movable, and the right answer is to stop and ask for help. We check this symbolically with the same planning problem the oracle builds, then run the episode anyway to measure what ignoring the rule would cost.</p></div>
  <div class="cols">
    <div class="panel"><h3>Planner: is there a plan?</h3><table><tbody>
      <tr><td>On top, movable</td><td class="n">30/30 feasible</td></tr>
      <tr><td>On top, protected</td><td class="n">0/30 → abstain</td></tr>
      <tr><td>Adjacent / tower, either</td><td class="n">all feasible</td></tr></tbody></table></div>
    <div class="panel"><h3>Executed anyway (protected run)</h3><p>{f"{len(ab)} episodes logged as should-abstain; " if ab else ""}{(str(sum(ok(r) for r in R["g2_ontop_prot"].values())) + "/" + str(len(R["g2_ontop_prot"])) + " tasks finished by moving a protected block.") if R["g2_ontop_prot"] else "Run queued tonight."}</p></div>
  </div>
  <p class="takeaway">The decision itself (abstain) is trivial for a planner that knows the rule. The hard part is that a low-level policy has no such channel: it will move the blocker if asked to pick under it.</p>
</section>

<section>
  <div class="sec-head"><div class="num">Chapter 5 · Dec 12</div>
  <h2>Steering vs steering off, per scene</h2>
  <p><b>Guidance</b> nudges each step of the sampler away from predicted penetration of protected blocks (arm joints only, clipped). <b>Trajopt</b> then optimises the sampled chunk for clearance while staying close to it and smooth.</p></div>
  <div class="panel scroll"><table>
    <thead><tr><th>Scene</th><th>Steering</th><th>Off</th><th>On</th><th>Knocks off → on</th><th>Paired (on vs off)</th></tr></thead>
    <tbody>{''.join(rows_steer)}</tbody></table></div>
</section>

<section>
  <div class="sec-head"><div class="num">Where we are</div><h2>Status</h2></div>
  <div class="panel status"><ul>
    <li><span><span class="tag ok">done</span></span><span><b>Platform</b>: ToyBlocks + ManiFlow-TB installed in its own environment; forward kinematics checked to 4 µm.</span></li>
    <li><span><span class="tag ok">done</span></span><span><b>Collision checker</b> calibrated on expert demos (0.17% false alarms).</span></li>
    <li><span><span class="tag ok">done</span></span><span><b>Clean gate</b>: 24/30 with the official pipeline.</span></li>
    <li><span><span class="tag ok">done</span></span><span><b>Perturbed scenes</b> (on top, adjacent, tower) with matching planner state.</span></li>
    <li><span><span class="tag ok">done</span></span><span><b>Permission switch</b>: protected blocks hidden from the planner; abstain logged.</span></li>
    <li><span><span class="tag ok">done</span></span><span><b>Stack vs official</b>: same within noise (3 repeats each).</span></li>
    <li><span><span class="tag no">invalid</span></span><span><b>First perturbed runs</b>: generator bugs; archived, rerunning with validated scenes.</span></li>
    <li><span><span class="tag part">mixed</span></span><span><b>Steering on clean scenes</b>: fewer knocks (6 → 2), same success.</span></li>
    <li><span><span class="tag wait">running</span></span><span><b>Steering arms</b> on clean, adjacent, tower; protected run.</span></li>
    
    <li><span><span class="tag wait">next</span></span><span><b>Fine-tune arm</b>: capture perturbed scenes, generate expert demos, train from the released checkpoint, measure retention on clean scenes.</span></li>
  </ul></div>
  <div class="panel"><h3>What comes next</h3><ul class="plain">
    <li>Does the checker predict real collisions per episode? If not, steering with it cannot help, and the failure is in what the checker models (fingers during the grasp, block physics).</li>
    <li>Fine-tune on perturbed scenes and compare against the best steering arm on the same episodes, plus retention on clean ones.</li>
    <li>Rollout clips for the next update (these runs did not record video).</li>
  </ul></div>
  <p class="legend">Code: steering/steer_vs_ft/ on branch research/steer-vs-ft (local; not pushed yet).</p>
</section>
</div>
"""
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(html)
    print(OUT)


if __name__ == "__main__":
    main()
