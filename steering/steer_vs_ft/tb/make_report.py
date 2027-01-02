"""Build the period report page (claude.ai artifact) from the run results. Re-run after each queue to refresh.

  .venv/bin/python make_report.py  -> ../report/steer_vs_ft_log.html
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import analyze as A  # noqa: E402
import check_run as C  # noqa: E402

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
.timeline{display:grid;grid-template-columns:repeat(auto-fit,minmax(130px,1fr));border-top:2px solid var(--line);margin-top:10px;row-gap:14px}
.timeline>div{padding:12px 12px 0 0;position:relative}
.timeline>div::before{content:"";position:absolute;top:-7px;left:0;width:12px;height:12px;border-radius:50%;background:var(--accent);border:2px solid var(--bg)}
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
.fx{display:grid;gap:8px}
.fxrow{display:grid;grid-template-columns:minmax(0,230px) minmax(0,1fr) 150px;gap:12px;align-items:center;font-size:14px;font-variant-numeric:tabular-nums}
.fxrow small{display:block;color:var(--muted);font-size:12px}
.fxt{position:relative;height:20px;border-radius:4px;background:var(--bg);border:1px solid var(--line)}
.fxt .z{position:absolute;left:50%;top:-3px;bottom:-3px;width:1px;background:var(--muted)}
.fxt .ci{position:absolute;top:9px;height:2px;background:var(--ink);opacity:.55}
.fxt .pt{position:absolute;top:4px;width:10px;height:10px;border-radius:50%;transform:translateX(-50%)}
.pt.up{background:var(--good)}.pt.dn{background:var(--bad)}.pt.ns{background:var(--muted)}
.fxrow .val{font-family:var(--mono);font-size:12px;text-align:right}
.fxgroup{font-family:var(--mono);font-size:12px;color:var(--accent);font-weight:600;padding-top:6px}
@media (max-width:640px){.fxrow{grid-template-columns:minmax(0,1fr) 120px}.fxrow .fxt{grid-column:1/-1;grid-row:2}}
.gal{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:14px;margin-top:10px}
.clip{border:1px solid var(--line);border-radius:8px;overflow:hidden;background:var(--panel)}
.clip video{display:block;width:100%;height:auto;background:#000}
.clip .cap{display:flex;justify-content:space-between;gap:8px;padding:7px 10px;font-size:13px;align-items:baseline}
.clip .cap b{font-weight:600}
.clip .res{font-family:var(--mono);font-size:11px;padding:1px 6px;border-radius:4px;white-space:nowrap}
.clip .res.ok{background:var(--good-soft);color:var(--good)}.clip .res.bad{background:var(--bad-soft);color:var(--bad)}
.clip .note{padding:0 10px 8px;font-size:12px;color:var(--muted)}
.tscroll{overflow-x:auto}.alltab{font-size:13px;min-width:720px}.alltab td,.alltab th{padding:5px 6px}.alltab small{font-family:var(--mono);font-size:11px}
.galgroup{margin-top:22px}.galgroup h3{margin-bottom:4px}\n.taskbox{border-left:3px solid var(--line);padding:6px 12px;margin:8px 0;font-size:14px;display:grid;gap:4px}.taskbox .muted{color:var(--muted);font-size:12px}.taskbox code{font-family:var(--mono);font-size:12px}
@media (max-width:760px){.gal{grid-template-columns:minmax(0,1fr)}}
"""


CLIPDIR = OUT.parent / "clips"


def lang_steps(steps):
    """the language input per high-level step: skill word + where the target heatmap points"""
    out = []
    for g in steps:
        v, _, rest = g.partition(" ")
        if v == "place" and " on " in rest:
            out.append(f'<code>"place"</code> → {rest.split(" on ", 1)[1]}')
        else:
            out.append(f'<code>"{v}"</code> → {rest}')
    return " · ".join(out)


def gallery(chapter):
    """Clips for one chapter, grouped by scene: a task header (goal + the language input the policy receives),
    then the arms side by side. Metadata from report/clips/clips_*.json (make_clips.py)."""
    meta = {}
    for f in sorted(CLIPDIR.glob("clips_*.json")):
        for m in json.load(open(f)):
            meta[(m["run"], m["ep"])] = m
    html = ""
    for ch, title, text, items in GALLERY:
        if ch != chapter:
            continue
        cards, head = "", None
        for run, ep, note in items:
            m = meta.get((run, ep))
            if m is None:
                continue
            USED.add(m["file"])
            okc = "ok" if m["outcome"] == "SUCCESS" else "bad"
            short = "success" if okc == "ok" else ("knocked a block" if "knocked" in m["outcome"] else "timed out")
            st = f"steering changed {m['steered_calls']} of {m['calls']} decisions" if m["calls"] and m["steered_calls"] else ""
            if head is None and m.get("task"):
                head = (f'<div class="taskbox"><div><b>Intended task:</b> {m["task"]}</div>'
                        f'<div><b>Language input, step by step:</b> {lang_steps(m.get("steps", []))}</div>'
                        f'<div class="muted">The policy only hears the skill word for the current step plus a heatmap on the target; the planner supplies the steps. Clips play at 2×; the band above each video repeats the task and shows the current language input.</div></div>')
            cards += (f'<div class="clip"><video controls muted playsinline preload="metadata" src="clips/{m["file"]}"></video>'
                      f'<div class="cap"><b>{m["arm"]}</b><span class="res {okc}">{short}</span></div>'
                      f'<div class="note">{st}{" · " if st and note else ""}{note}</div></div>')
        if cards:
            html += f'<div class="galgroup"><h3>{title}</h3><p>{text}</p>{head or ""}<div class="gal">{cards}</div></div>'
    return html


USED = set()
GALLERY = [  # (chapter, title, text, [(run, dataset episode, note)])
    ("headline", "Neighbour 5 mm · scene 9: the main story in one scene",
     "Steering off, the open fingers descend into the gap and push the neighbour within 9 s. Risk-gated and grasp-mode guidance act on only 2–3 decisions and finish the task. Always-on guidance acts on every decision and hovers beside the target until time runs out. Best-of-8 also runs out of time here.",
     [("vid_adj_none", 9, ""), ("vid_adj_adapt", 9, ""), ("vid_adj_gmode", 9, ""), ("vid_adj_guide", 9, ""),
      ("vid_adj_bon", 9, "baseline, not steering: keeps the clearest of 8 draws")]),
    ("headline", "Tower of 3 · scene 12: guidance avoids the tower",
     "Steering off, the carried block clips the tower while placing. Risk-gated guidance acts on 2 decisions and completes the task; best-of-8 also succeeds, switching draws on 3 decisions.",
     [("vid_tow3_none", 12, ""), ("vid_tow3_adapt", 12, ""), ("vid_tow3_bon", 12, "baseline, not steering")]),
    ("clean", "Clean scene: the reference",
     "The released policy on unmodified scenes. In scene 0 both arms succeed and the gate never fires. Scene 3 shows the typical clean failure: the carried block knocks the stack while placing, the contact problem that clutter makes worse.",
     [("vid_clean_none", 0, ""), ("vid_clean_adapt", 0, "gate never fired"), ("vid_clean_none", 3, "")]),
    ("permission", "Block on the target (movable): the planner moves it first",
     "The planner's state includes the extra block, so it plans to remove it before picking the target. Scene 1 succeeds; in scene 2 a block is knocked during the very first pick (block f), before anything is moved.",
     [("vid_ontop_none", 1, ""), ("vid_ontop_none", 2, "")]),
    ("dose", "Tower of 3 · scene 10: too much steering stalls",
     "Here the gate fires on 25 decisions near the tower and the arm never completes the pick: the dose effect of this chapter in one episode.",
     [("vid_tow3_none", 10, ""), ("vid_tow3_adapt", 10, "")]),
    ("checker", "Neighbour 5 mm · scene 3: where every steering method fails",
     "Risk-gated guidance still knocks during the pick; grasp-mode guidance gets the first block out but knocks while placing; always-on guidance stalls. Best-of-8 succeeds, but it kept the policy's own first draw at every decision, so this success is run-to-run luck, not selection.",
     [("vid_adj_none", 3, ""), ("vid_adj_adapt", 3, ""), ("vid_adj_gmode", 3, ""), ("vid_adj_guide", 3, ""),
      ("vid_adj_bon", 3, "never picked a different draw")]),
    ("checker", "Tower of 3 · scene 8: guidance is not enough",
     "Guidance acts on 5 decisions but the fingers still hit the tower: the checker is about 1 cm optimistic near stacks.",
     [("vid_tow3_none", 8, ""), ("vid_tow3_adapt", 8, "")]),
    ("sweep", "Neighbour 5 mm · scene 1: a counter-example (noise)",
     "Steering off succeeds; risk-gated guidance knocks a block on the same scene. Part of this is simulator noise (repeat runs of the same scene disagree often), which is why every number in this report is paired and averaged over 29–44 scenes.",
     [("vid_adj_none", 1, ""), ("vid_adj_adapt", 1, ""), ("vid_adj_gmode", 1, "")]),
    ("reach", "Target 14 cm toward the base · scene 0",
     "The arm has to pick right in front of its own base, a posture the demos never contain. Frozen and guided runs both time out; guidance only avoids collisions and has nothing to say about reaching.",
     [("vid_reach14_none", 0, ""), ("vid_reach14_adapt", 0, "")]),
    ("reach", "Target 14 cm toward the base · scene 4",
     "Another near-base scene: the arm stalls in the same way with and without steering.",
     [("vid_reach14_none", 4, ""), ("vid_reach14_adapt", 4, "")]),
    ("ft", "Neighbour 5 mm · scene 9: steering and the specialist fix it",
     "Frozen knocks the neighbour; risk-gated guidance finishes. FT-Mix and FT-Clean avoid the knock but time out; the specialist (FT-Adjacent, trained only on scenes like this) completes the task.",
     [("vid_adj_none", 9, ""), ("vid_adj_adapt", 9, ""), ("vid_adj_ftmix", 9, ""), ("vid_adj_ftclean", 9, ""), ("vid_adj_ftadj16k", 9, "")]),
    ("ft", "Neighbour 5 mm · scene 8: only FT-Mix succeeds",
     "Frozen and guided runs time out; FT-Mix, which saw neighbour demos, completes the task. The specialist gets three steps done, then knocks a block. A single scene, but the opposite of scene 9.",
     [("vid_adj_none", 8, ""), ("vid_adj_adapt", 8, ""), ("vid_adj_ftmix", 8, ""), ("vid_adj_ftclean", 8, ""), ("vid_adj_ftadj16k", 8, "")]),
    ("ft", "Neighbour 5 mm · scene 5: fine-tuning breaks a scene the frozen policy solved",
     "Frozen and guided runs succeed; all three fine-tuned policies, the specialist included, knock a block.",
     [("vid_adj_none", 5, ""), ("vid_adj_adapt", 5, ""), ("vid_adj_ftmix", 5, ""), ("vid_adj_ftclean", 5, ""), ("vid_adj_ftadj16k", 5, "")]),
    ("ft", "Tower of 3 · scene 12",
     "Frozen clips the tower; guidance, FT-Clean and the specialist succeed; FT-Mix stalls.",
     [("vid_tow3_none", 12, ""), ("vid_tow3_adapt", 12, ""), ("vid_tow3b_ftmix", 12, ""), ("vid_tow3b_ftclean", 12, ""), ("vid_tow3b_ftadj16k", 12, "")]),
    ("ft", "Clean scene 3: retention",
     "Frozen knocks the stack while placing; guidance, FT-Clean and the specialist succeed; FT-Mix stalls.",
     [("vid_clean_none", 3, ""), ("vid_clean_adapt", 3, ""), ("vid_clean_ftmix", 3, ""), ("vid_clean_ftclean", 3, ""), ("vid_clean_ftadj16k", 3, "")]),
    ("ft", "Target 14 cm toward the base · scene 0",
     "FT-Clean and the specialist complete this near-base scene. That is not typical: on first pick and place over 40 such scenes, FT-Clean is 21 points worse than the frozen policy and the specialist 29 points worse.",
     [("vid_reach14_none", 0, ""), ("vid_reach14_adapt", 0, ""), ("vid_reach14_ftmix", 0, ""), ("vid_reach14_ftclean", 0, ""), ("vid_reach14_ftadj16k", 0, "")]),
    ("ft", "Target 14 cm toward the base · scene 4: everyone fails",
     "No policy finishes the task. The specialist gives up earliest among the arms that complete the first pick: it times out on the first placement.",
     [("vid_reach14_none", 4, ""), ("vid_reach14_adapt", 4, ""), ("vid_reach14_ftmix", 4, ""), ("vid_reach14_ftclean", 4, ""), ("vid_reach14_ftadj16k", 4, "")]),
    ("ft", "Target 14 cm toward the base · scene 7",
     "Picked because outcomes differed in earlier runs, so not evidence. Both earlier frozen runs solved the first pick and place here and both specialist runs failed it. Same pattern in this recording: the specialist times out on the very first pick. Guidance finishes the task.",
     [("vid_reach14b_none", 7, ""), ("vid_reach14b_adapt", 7, ""), ("vid_reach14b_ftadj16k", 7, "")]),
    ("ft", "Target 14 cm toward the base · scene 13",
     "Picked because outcomes differed in earlier runs, so not evidence. Same selection. The specialist picks the block but times out placing it; the frozen policy gets through the first pick and place, then knocks a block.",
     [("vid_reach14b_none", 13, ""), ("vid_reach14b_adapt", 13, ""), ("vid_reach14b_ftadj16k", 13, "")]),
    ("ft", "Target 14 cm toward the base · scene 16",
     "Picked because outcomes differed in earlier runs, so not evidence. Same selection, but in this recording the specialist finishes the whole task, while the frozen policy knocks a block on the last placement. Single rollouts vary this much.",
     [("vid_reach14b_none", 16, ""), ("vid_reach14b_adapt", 16, ""), ("vid_reach14b_ftadj16k", 16, "")]),
    ("ft", "Target 14 cm toward the base · scene 45",
     "Picked because outcomes differed in earlier runs, so not evidence. Same selection. The specialist times out without completing the first placement; the frozen policy finishes the task. The guided run times out although guidance never acted.",
     [("vid_reach14b_none", 45, ""), ("vid_reach14b_adapt", 45, ""), ("vid_reach14b_ftadj16k", 45, "")]),
    ("ft", "Target 14 cm toward the base · scene 51",
     "Picked because outcomes differed in earlier runs, so not evidence. Same selection. The specialist times out on the very first pick. Guidance never acted in the successful guided run, so its win over the frozen run is run-to-run luck.",
     [("vid_reach14b_none", 51, ""), ("vid_reach14b_adapt", 51, ""), ("vid_reach14b_ftadj16k", 51, "")]),
    ("ft", "Target 14 cm toward the base · scene 62",
     "Picked because outcomes differed in earlier runs, so not evidence. The only scene with the opposite record: both earlier frozen runs failed the first pick and place and both specialist runs solved it. In this recording all three solve it, and only the frozen policy finishes the task.",
     [("vid_reach14b_none", 62, ""), ("vid_reach14b_adapt", 62, ""), ("vid_reach14b_ftadj16k", 62, "")]),
]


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


def pm(bases, arm, metric="skill1", field="ok"):
    """Arm minus per-episode mean of baseline repeats; bootstrap CI and sign-flip permutation p (as paired_multi.py)."""
    import numpy as np
    A.METRIC = metric
    val = (lambda r: float(A.is_ok(r))) if field == "ok" else (lambda r: float(bool(r.get("collision"))))
    if not arm or any(not b for b in bases):
        return None
    keys = sorted(set(arm).intersection(*[set(b) for b in bases]))
    d = np.array([val(arm[k]) - np.mean([val(b[k]) for b in bases]) for k in keys])
    rng = np.random.default_rng(0)
    boot = [rng.choice(d, len(d)).mean() for _ in range(5000)]
    perm = np.mean([abs((d * rng.choice([-1, 1], len(d))).mean()) >= abs(d.mean()) - 1e-12 for _ in range(5000)])
    A.METRIC = "task"
    return len(keys), d.mean(), np.percentile(boot, 2.5), np.percentile(boot, 97.5), perm


def fxrow(label, sub, r, good_if_neg=False):
    if r is None:
        return f'<div class="fxrow"><div>{label}<small>{sub}</small></div><div class="fxt"><div class="z"></div></div><div class="val">running</div></div>'
    n, m, lo, hi, p = r
    ptext = 'p&lt;0.01' if p < 0.01 else f'p={p:.2f}'
    pos = lambda v: 50 + 50 * max(-1, min(1, v / 0.5))
    sig = lo > 0 or hi < 0
    better = (m < 0) if good_if_neg else (m > 0)
    cls = ("up" if better else "dn") if sig else "ns"
    return (f'<div class="fxrow"><div>{label}<small>{sub}</small></div><div class="fxt"><div class="z"></div>'
            f'<div class="ci" style="left:{pos(lo):.1f}%;width:{pos(hi) - pos(lo):.1f}%"></div>'
            f'<div class="pt {cls}" style="left:{pos(m):.1f}%"></div></div>'
            f'<div class="val">{100 * m:+.0f} pts [{100 * lo:+.0f}, {100 * hi:+.0f}] {ptext}</div></div>')


def pmr(bases, arms, metric="skill1", field="ok"):
    """like pm, but the arm is a list of repeat runs averaged per scene"""
    import numpy as np
    A.METRIC = metric
    val = (lambda r: float(A.is_ok(r))) if field == "ok" else (lambda r: float(bool(r.get("collision"))))
    arms = [a for a in arms if a]
    if not arms or any(not b for b in bases):
        return None
    keys = sorted(set.intersection(*[set(a) for a in arms], *[set(b) for b in bases]))
    if not keys:
        return None
    d = np.array([np.mean([val(a[k]) for a in arms]) - np.mean([val(b[k]) for b in bases]) for k in keys])
    rng = np.random.default_rng(0)
    boot = [rng.choice(d, len(d)).mean() for _ in range(5000)]
    perm = np.mean([abs((d * rng.choice([-1, 1], len(d))).mean()) >= abs(d.mean()) - 1e-12 for _ in range(5000)])
    A.METRIC = "task"
    return len(keys), d.mean(), np.percentile(boot, 2.5), np.percentile(boot, 97.5), perm


def ft_fam():
    """(title, frozen runs, frozen + guidance runs, family): complete runs only, clean = the 60-scene set for every arm"""
    import ft_adj_summary as S
    return [(t, S.BASE[f], C.done(S.FROZEN_STEER[f]), f) for t, f in (("Clean scenes (retention)", "clean"), ("Target 14 cm toward the base", "reach14"),
                                                                     ("Neighbour 5 mm", "adj5"), ("Tower of 3", "tow3"))]


def ft_fx(metric):
    import ft_adj_summary as S
    html = ""
    for fl, fr, steer, f in ft_fam():
        bases = [load(r) for r in fr]
        html += f'<div class="fxgroup">{fl}</div>'
        for lab, runs, sub in [("Risk-gated guidance", steer, "inference-time, frozen weights")] + [
                (q, S.ft(pre, f), "fine-tuned, steering off") for q, pre in FT_ARMS] + [
                ("FT-Clean + guidance", S.ft("ftclean", f, "adapt"), "fine-tuned, steering on"),
                ("FT-Adjacent 16k + guidance", S.ft("ftadj16k", f, "adapt"), "fine-tuned, steering on"),
                ("FT-Adj+Clean 16k + guidance", S.ft("ftadjcl16k", f, "adapt"), "fine-tuned, steering on")]:
            if runs:
                html += fxrow(lab, f"{sub} · {len(runs)} run{'s' if len(runs) > 1 else ''}", pmr(bases, [load(x) for x in runs], metric))
    return html


FT_ARMS = [("FT-Mix", "ftmix"), ("FT-Clean", "ftclean"), ("FT-Adjacent, 8k steps", "ftadj8k"), ("FT-Adjacent, 16k steps", "ftadj16k"),
           ("FT-Adj+Clean, 16k steps", "ftadjcl16k")]


def ft_curve():
    import all_results as AR
    import numpy as np
    fz = {"clean": ("Clean (60 scenes)", ["fz_clean_none", "fz_clean_none_r2"]), "adj5": ("Neighbour 5 mm (40)", ["g2_adj_none", "g2_adj_probe"]),
          "reach14": ("Target 14 cm toward the base (40)", ["reach014_none", "reach014_probe"]), "tow3": ("Tower of 3 (31)", ["sw_tow3_none", "sw_tow3_probe"])}
    A.METRIC = "skill1"
    out = ""
    for f, (name, fr) in fz.items():
        base = AR.per_scene(fr, lambda r: float(A.is_ok(r)))
        out += f'<tr><td>{name}</td><td class="n"><b>{100 * np.mean(list(base.values())):.0f}</b></td>'
        for k in ("2k", "4k", "8k", "16k"):
            out += ft_cell(base, [r.replace("ftadj8k", f"ftadj{k}") for r in AR.FT(f)["FT-Adjacent 8k"]])[0]
        out += "</tr>"
    A.METRIC = "task"
    return out


def ft_blend():
    """first pick-and-place: frozen, blends, specialist, steering off"""
    import all_results as AR
    import ft_adj_summary as S
    A.METRIC = "skill1"
    val = lambda r: float(A.is_ok(r))  # noqa: E731
    out = ""
    for f, name in (("adj5", "Neighbour 5 mm (40)"), ("tow3", "Tower of 3 (31)"), ("reach14", "Target 14 cm toward the base (40)"), ("clean", "Clean (60)")):
        base = AR.per_scene(S.BASE[f], val)
        out += f'<tr><td>{name}</td><td class="n"><b>{100 * sum(base.values()) / len(base):.0f}</b></td>'
        out += "".join(ft_cell(base, S.ft(p, f))[0] for p in ("interp25", "interp50", "interp75", "ftadj16k")) + "</tr>"
    A.METRIC = "task"
    return out


def test_table(metric):
    """fresh Test scenes (t_* runs), every arm vs frozen; confirm_analysis does the pairing"""
    import confirm_analysis as X
    import numpy as np
    A.METRIC = metric
    out = ""
    for fams, name in ((X.POOL, "<b>Neighbour + tower together</b>"), (["adj5"], "Neighbour 5 mm"), (["tow3"], "Tower of 3"),
                       (["reach14"], "Target 14 cm toward the base"), (["clean"], "Clean")):
        base, _ = X.scenes("fz", fams, "none")
        out += f'<tr><td>{name}</td><td class="n">{len(base)}</td><td class="n"><b>{100 * np.mean(list(base.values())):.0f}</b></td>'
        for _, arm, mode in X.ARMS[1:]:
            x, _ = X.scenes(arm, fams, mode)
            if x is None:
                out += '<td class="n muted">—</td>'
                continue
            r = X.compare(base, x, X.goals(fams), np.random.default_rng(0))
            sig = r["lo"] > 0 or r["hi"] < 0
            col = ("color:var(--good)" if r["d"] > 0 else "color:var(--bad)") if sig else "color:var(--muted)"
            out += f'<td class="n">{100 * r["b"]:.0f} <small style="{col}">{r["d"]:+.0f}{"*" if sig else ""}</small></td>'
        out += "</tr>"
    A.METRIC = "task"
    return out


def ft_cell(base, runs):
    import all_results as AR
    import numpy as np
    x = AR.per_scene(runs, lambda r: float(A.is_ok(r)))
    ks = sorted(set(x) & set(base))
    d = np.array([x[k] - base[k] for k in ks])
    rng = np.random.default_rng(0)
    lo, hi = np.percentile([rng.choice(d, len(d)).mean() for _ in range(3000)], [2.5, 97.5])
    sig = lo > 0 or hi < 0
    col = ("color:var(--good)" if d.mean() > 0 else "color:var(--bad)") if sig else "color:var(--muted)"
    dt = f'<small style="{col}">{100 * d.mean():+.0f}{"*" if sig else ""}</small>'
    return f'<td class="n">{100 * np.mean([x[k] for k in ks]):.0f} {dt}</td>', len(ks), 100 * np.mean([base[k] for k in ks]), \
        100 * np.mean([x[k] for k in ks]), dt


def ft_steer():
    import all_results as AR
    A.METRIC = "skill1"
    out = ""
    import ft_adj_summary as S
    rows = []
    for f, fam in (("adj5", "Neighbour 5 mm"), ("tow3", "Tower of 3"), ("reach14", "Target 14 cm toward the base"), ("clean", "Clean")):
        models = [("Frozen", S.BASE[f], C.done(S.FROZEN_STEER[f]))] + [
            (lab.replace("FT-Adj ", "FT-Adjacent "), S.ft(p, f), S.ft(p, f, "adapt")) for lab, p in S.MODELS]
        models = [m for m in models if m[1] and m[2]]
        rows += [(fam if i == 0 else "", *m) for i, m in enumerate(models)]
    for fam, model, off, on in rows:
        _, n, b, x, dt = ft_cell(AR.per_scene(off, lambda r: float(A.is_ok(r))), on)
        out += (f'<tr><td>{fam}</td><td>{model}</td><td class="n">{n}</td><td class="n">{b:.0f}</td><td class="n">{x:.0f}</td>'
                f'<td class="n">{dt}</td></tr>')
    A.METRIC = "task"
    return out


def fail_mix():
    def agg(runs):
        n = s_ = k = t = 0
        for run in runs:
            for r in load(run).values():  # load() reads the merged file once (the glob counted shards + merged)
                n += 1
                if r.get("success_once") and not r.get("collision"):
                    s_ += 1
                elif r.get("collision"):
                    k += 1
                else:
                    t += 1
        return (n, s_ / n, k / n, t / n) if n else None
    out = ""
    import ft_adj_summary as S
    for fl, fr, steer, f in ft_fam():
        arms = [("Frozen", fr), ("Risk-gated guidance", steer)] + [(q, S.ft(pre, f)) for q, pre in FT_ARMS]
        for i, (an, runs) in enumerate(arms):
            a = agg(C.done(runs))
            if a:
                out += (f'<tr><td>{fl if i == 0 else ""}</td><td>{an}</td><td class="n">{a[0]}</td><td class="n">{a[1]:.2f}</td>'
                        f'<td class="n">{a[2]:.2f}</td><td class="n">{a[3]:.2f}</td></tr>')
    return out


def all_table(metric):
    import all_results as AR
    head = "".join(f'<th class="n">{a}</th>' for a in AR.ARMS)
    body = ""
    for name, n, cells in AR.table(metric):
        tds = f'<td class="n"><b>{cells[0][0]:.0f}</b></td>'
        for c in cells[1:]:
            if c is None:
                tds += '<td class="n muted">—</td>'
                continue
            col = ("color:var(--good)" if c[1] > 0 else "color:var(--bad)") if c[2] else "color:var(--muted)"
            nn = f'<br><small>n={c[3]}</small>' if c[3] else ""
            tds += f'<td class="n">{c[0]:.0f} <small style="{col}">{c[1]:+.0f}{"*" if c[2] else ""}</small>{nn}</td>'
        body += f'<tr><td>{name}</td><td class="n">{n}</td>{tds}</tr>'
    return (f'<div class="tscroll"><table class="alltab"><thead><tr><th>Scene condition</th><th class="n">scenes</th>{head}</tr></thead>'
            f'<tbody>{body}</tbody></table></div>')


def main():
    R = {k: load(k) for k in ["gateA_official", "gateA_none", "g2_ontop_none", "g2_adj_none", "g2_adj_probe",
                              "g2_tow_none", "g2_tow_probe", "clean_guide", "clean_gt", "g2_adj_guide", "g2_adj_adapt",
                              "g2_adj_bon", "g2_tow_guide", "g2_tow_adapt", "g2_tow_bon", "g2_ontop_prot",
                              "gateA_official_r2", "gateA_none_r2", "gateA_official_r3", "gateA_none_r3",
                              "g2_adj_adaptm", "g2_adj_adapte", "g2_tow_adaptm", "g2_tow_adapte", "g2_adj_guidesa",
                              "g2_tow_guidesa", "clean_guidesa"]}
    def dose(run):
        f = A.RUNS / run / "steer.jsonl"
        if not f.exists():
            return None
        L = [json.loads(x) for x in open(f)]
        n = sum(len(e["env"]) for e in L)
        return sum(sum(e["risky"]) for e in L) / n if L and "risky" in L[0] else 1.0
    DOSE = [("Risk-gated", "adapt"), ("Risk-gated + hold 3 calls", "adapte"), ("Gate at 1.5 cm margin", "adaptm"),
            ("Always-on", "guide"), ("Always-on, stage-aware", "guidesa")]
    fx_dose = ""
    for fl, f, _ in [("Neighbour 5 mm", "adj", 0), ("Tower", "tow", 0)]:
        bases = [R[f"g2_{f}_none"], R[f"g2_{f}_probe"]]
        fx_dose += f'<div class="fxgroup">{fl}</div>'
        for an, a in DOSE:
            d = dose(f"g2_{f}_{a}")
            fx_dose += fxrow(an, f"guides {100 * d:.0f}% of decisions" if d is not None else "", pm(bases, R[f"g2_{f}_{a}"], "skill1"))
    SW = [("Neighbour gap 2 mm", "sw_adj002"), ("Neighbour gap 5 mm", "g2_adj"), ("Neighbour gap 10 mm", "sw_adj01"),
          ("Neighbour gap 20 mm", "sw_adj02"), ("Neighbour gap 40 mm", "sw_adj04"), ("Tower, 1 block", "sw_tow1"),
          ("Tower, 2 blocks", "g2_tow"), ("Tower, 3 blocks", "sw_tow3")]
    A.METRIC = "skill1"
    fx_sweep = ""
    for lab, pre in SW:
        bases = [load(f"{pre}_none"), load(f"{pre}_probe")]
        fr = [sum(A.is_ok(r) for r in b.values()) / max(1, len(b)) for b in bases]
        fx_sweep += f'<div class="fxgroup">{lab} · steering off {sum(fr) / 2:.2f}</div>'
        fx_sweep += fxrow("Risk-gated guidance", "", pm(bases, load(f"{pre}_adapt"), "skill1"))
        fx_sweep += fxrow("Best-of-8 (baseline)", "", pm(bases, load(f"{pre}_bon"), "skill1"))
    fx_gm = ""
    for lab, pre in SW[:4]:
        bases = [load(f"{pre}_none"), load(f"{pre}_probe")]
        fx_gm += f'<div class="fxgroup">{lab}</div>'
        fx_gm += fxrow("Risk-gated guidance", "clearance only", pm(bases, load(f"{pre}_adapt"), "skill1"))
        if (A.RUNS / f"{pre}_gate").exists():
            fx_gm += fxrow("Same gate, no rotation term", "ablation", pm(bases, load(f"{pre}_gate"), "skill1"))
        fx_gm += fxrow("Grasp-mode guidance", "gate + rotate toward parallel", pm(bases, load(f"{pre}_gmode"), "skill1"))
    A.METRIC = "task"
    FAM = [("Neighbour 5 mm from target", "adj", 40), ("Two-block tower near the path", "tow", 29)]
    ARMS = [("Risk-gated guidance", "adapt", "guides only chunks predicted to collide"),
            ("Always-on guidance", "guide", "cost gradient at every sampler step"),
            ("Best-of-8 selection", "bon", "baseline, not steering: 8 draws, keep the clearest")]
    fx = {}
    for _, f, _n in FAM:
        bases = [R[f"g2_{f}_none"], R[f"g2_{f}_probe"]]
        for _, a, _s in ARMS:
            fx[(f, a, "skill1")] = pm(bases, R[f"g2_{f}_{a}"], "skill1")
            fx[(f, a, "task")] = pm(bases, R[f"g2_{f}_{a}"], "task")
            fx[(f, a, "coll")] = pm(bases, R[f"g2_{f}_{a}"], "task", "collision")
    fx_skill = "".join(f'<div class="fxgroup">{fl}</div>' + "".join(fxrow(an, asub, fx[(f, a, "skill1")]) for an, a, asub in ARMS) for fl, f, _ in FAM)
    fx_coll = "".join(f'<div class="fxgroup">{fl}</div>' + "".join(fxrow(an, "", fx[(f, a, "coll")], True) for an, a, _ in ARMS) for fl, f, _ in FAM)
    A.METRIC = "skill1"
    s1 = lambda rec: f"{sum(A.is_ok(r) for r in rec.values())}/{len(rec)}" if rec else "–"
    arm_rows = []
    for fl, f, _ in FAM:
        for an, a, _ in [("Steering off (run 1)", "none", ""), ("Steering off (run 2)", "probe", "")] + ARMS:
            rec = R[f"g2_{f}_{a}"]
            t = fx.get((f, a, "task"))
            arm_rows.append(f"<tr><td>{fl}</td><td>{an}</td><td class='n'>{s1(rec)}</td>"
                            f"<td class='n'>{sum(ok(r) for r in rec.values())}/{len(rec) if rec else 0}</td><td class='n'>{coll(rec)}</td>"
                            f"<td class='n'>{f'{100 * t[1]:+.0f} pts, p={t[4]:.2f}' if t else '–'}</td></tr>")
    A.METRIC = "task"
    adj_none = R["g2_adj_none"]
    adj_keys = sorted(set(adj_none) | set(R["g2_adj_guide"]) | set(R["g2_adj_adapt"]))
    ab = []
    if Path(A.RUNS / "g2_ontop_prot" / "abstain.jsonl").exists():
        ab = [json.loads(x) for x in open(A.RUNS / "g2_ontop_prot" / "abstain.jsonl")]

    rows_steer = []
    for fam, base, arms in [("Clean", R["gateA_none"], [("guidance", R["clean_guide"]), ("guidance + trajopt", R["clean_gt"])])]:
        for name, rec in arms:
            k = sum(ok(r) for r in rec.values())
            rows_steer.append(f"<tr><td>{fam}</td><td>{name}</td><td class='n'>{sum(ok(r) for r in base.values())}/{len(base)}</td>"
                              f"<td class='n'>{(str(k) + '/' + str(len(rec))) if rec else 'queued'}</td>"
                              f"<td class='n'>{coll(base)} → {coll(rec)}</td><td class='n'>{ptxt(base, rec) if rec else ''}</td></tr>")

    html = f"""<!DOCTYPE html>
<html lang="en">
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Steer vs Fine-Tune Log</title>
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
  <div class="eyebrow">ToyBlocks + ManiFlow-TB · Dec 11, 2026 – Jan 2, 2027 · new project, follows "Steerable Policy Log"</div>
  <h1>When is steering enough? First baselines on a cluttered block world</h1>
  <p>New question from the mentor proposal: for a robot policy facing a changed scene, when does an inference-time fix (steering) suffice, and when do we need to retrain it? We moved to Ai2's ToyBlocks simulator with its released ManiFlow-TB policy, built a steering stack, a perturbed-scene generator and a permission switch, and ran the first baselines. Since then we fine-tuned the policy four ways and compared every version with steering on the same scenes. On the scenes we developed on, steering the released policy helped clearly with clutter, and one fine-tune matched it beside a neighbour block. On 210 fresh scenes most of those gains shrink: steering still prevents knocks, but success rises only 8 points, within noise. What holds on both sets is the cost of narrow fine-tuning: the specialist gets much worse when the target moves. The newest results come first.</p>
  <div class="timeline">
    <div><div class="date">Dec 11</div><div class="what">Platform chosen, installed, FK checked</div></div>
    <div><div class="date">Dec 11</div><div class="what">Steering stack + perturbed scenes</div></div>
    <div><div class="date">Dec 11</div><div class="what">Permission switch: planner check</div></div>
    <div><div class="date">Dec 12 04:15</div><div class="what">Clean gate passed: 24/30</div></div>
    <div><div class="date">Dec 12 05:00</div><div class="what">Frozen policy on perturbed scenes</div></div>
    <div><div class="date">Dec 12 11:40</div><div class="what">Generator bug found, reruns</div></div>
    <div><div class="date">Dec 12 15:05</div><div class="what">Risk-gated guidance works</div></div>
    <div><div class="date">Dec 13 08:15</div><div class="what">Difficulty sweep done</div></div>
    <div><div class="date">Dec 13 10:45</div><div class="what">Grasp-mode steering</div></div>
    <div><div class="date">Dec 15 18:20</div><div class="what">Target outside the training workspace</div></div>
    <div><div class="date">Dec 16 03:14</div><div class="what">Fine-tune data audit passed</div></div>
    <div><div class="date">Dec 16 09:42</div><div class="what">FT-Mix / FT-Clean evaluated</div></div>
    <div><div class="date">Dec 16 17:59</div><div class="what">GPU crash; specialist arm queued</div></div>
    <div><div class="date">Dec 20 08:24</div><div class="what">Specialist, training curve and steering-on-FT done</div></div>
    <div><div class="date">Dec 31 23:22</div><div class="what">Repeats done; steering tested on every fine-tune</div></div>
    <div><div class="date">Jan 1 06:44</div><div class="what">Neighbour + clean fine-tune: first clear gain</div></div>
    <div><div class="date">Jan 2 04:57</div><div class="what">Fresh scenes: blend not confirmed, gains shrink</div></div>
  </div>
</header>

<section>
  <div class="sec-head"><div class="num">Fresh scenes · Jan 2</div>
  <h2>On scenes we had never used, most gains shrink</h2>
  <p>Everything else in this report was measured on the same development scenes, which also guided our choices. So we ran the main arms on 210 scenes from the separate test set, never used for any run or training, with the analysis and predictions written down first. They cover more stacking goals too: 9 for neighbour and tower scenes, against 5 before.</p></div>
  <div class="panel"><h3>First pick-and-place success (%)</h3><div class="tscroll"><table><thead><tr><th>Scenes</th><th class="n">n</th><th class="n">Released</th><th class="n">25% blend</th><th class="n">Released + steering</th><th class="n">FT-Adj+Clean</th><th class="n">Specialist</th><th class="n">Blend + steering</th></tr></thead><tbody>{test_table("skill1")}</tbody></table></div></div>
  <div class="panel"><h3>Whole-task success (%)</h3><div class="tscroll"><table><thead><tr><th>Scenes</th><th class="n">n</th><th class="n">Released</th><th class="n">25% blend</th><th class="n">Released + steering</th><th class="n">FT-Adj+Clean</th><th class="n">Specialist</th><th class="n">Blend + steering</th></tr></thead><tbody>{test_table("task")}</tbody></table></div>
  <p class="legend">Small number = change vs the released policy on the same scenes, in points; * = 95% interval excludes zero, not corrected for multiple tests. Released policy and 25% blend: 2 runs; the other arms: 1 run, second runs queued.</p></div>
  <div class="panel"><h3>Predictions against results</h3><table><tbody>
    <tr><td><b>25% blend gains 5–15 points on neighbour + tower scenes</b> (main test)</td><td><span class="tag no">no</span></td><td>+1 [−8, +11]</td></tr>
    <tr><td>25% blend loses at most 5 points on moved targets and clean scenes</td><td><span class="tag ok">yes</span></td><td>+8 and +7</td></tr>
    <tr><td>Steering clearly beats the released policy on neighbour + tower scenes</td><td><span class="tag no">no</span></td><td>+8 [−1, +17]</td></tr>
    <tr><td>The specialist loses 15 or more points on moved targets</td><td><span class="tag ok">yes</span></td><td>−27 [−39, −12]</td></tr></tbody></table></div>
  <p class="takeaway">Steering still does its direct job on new scenes: knocks on neighbour and tower scenes fall from 43% to 22% of runs (p = 0.001). But many of the saved runs now time out instead. In the first pick and place, timeouts rise from 13% to 27%, so success gains only 8 points, within noise, against 21 on the development scenes. On towers it still gains 18 (p = 0.04); beside a neighbour only 2.</p>
  <p class="takeaway">The cost of narrow fine-tuning holds up: the specialist loses 27 points on moved targets and 28 on clean scenes (both p &lt; 0.001). The gain of FT-Adj+Clean beside a neighbour does not: +4 here against +21 before.</p>
  <p class="takeaway warn">Read the development-scene gains in the rest of this report as optimistic. The limits here: one run for most arms, 30 tower scenes with 4 goals, and a test that could miss a true gain of 5–10 points.</p>
</section>

<section>
  <div class="sec-head"><div class="num">The headline · Dec 12 15:05</div>
  <h2>Steering helps when it acts only on predicted collisions</h2>
  <p>Two kinds of clutter the released policy has trouble with. Each arm is compared with the average of two steering-off runs on the same scenes. <b>First pick-and-place</b> = the first block is picked and placed without knocking anything (this is the step the clutter affects). Dot = change in percentage points, line = 95% bootstrap interval; green or red = interval excludes zero.</p></div>
  <div class="panel"><h3>First pick-and-place success: change vs steering off</h3><div class="fx">{fx_skill}</div>
  <p class="legend">Axis runs from −50 to +50 points; the vertical line is zero. 40 paired scenes (neighbour) and 29 (tower).</p></div>
  <div class="panel"><h3>Knocked a block: change vs steering off (lower is better)</h3><div class="fx">{fx_coll}</div></div>
  <p class="takeaway">Guidance on every step removes knocks but makes the arm stall, so success barely moves. Applying the same guidance only when the frozen chunk is predicted to collide (5–6% of decisions) keeps the knock reduction and raises success by about 17 points in both scene types, at the frozen policy's latency. <b>On fresh scenes (Jan 2) the knock reduction holds, but the success gain is smaller and within noise;</b> see the section above.</p>
  <p class="legend">Rollout clips below: the same scene and seed for every arm. Timeline under each video: <b>orange</b> = steering changed the plan, <b>red</b> = a block was knocked, white = now; the outcome shows in the last seconds. Clips are examples from separate recording runs, not the statistics.</p>
  {gallery("headline")}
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
  <p class="legend">Best-of-N sampling is reported only as a separately labelled selection baseline, not as steering. Collision checker: differentiable forward kinematics of the arm as spheres, blocks as boxes; it matches recorded link poses to 4 µm and flags penetration on only 0.17% of 15.5k expert frames (0% beyond 5 mm).</p>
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
  {gallery("clean")}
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
    {dotrow("Steering off, run 1", adj_none, adj_keys)}
    {dotrow("Steering off, run 2", R["g2_adj_probe"], adj_keys)}
    {dotrow("Always-on guidance", R["g2_adj_guide"], adj_keys)}
    {dotrow("Risk-gated guidance", R["g2_adj_adapt"], adj_keys)}
    {dotrow("Best-of-8 (baseline)", R["g2_adj_bon"], adj_keys)}
    <p class="legend">Whole-task success per episode. The two steering-off runs disagree on many episodes: that is simulator noise, which is why every arm is compared with their average.</p>
  </div>
  <p class="takeaway">The 5 mm neighbour roughly halves first pick-and-place success (about 0.88 on clean scenes to 0.43). The tower costs less (0.66), and its failures are mostly knocks while carrying or placing.</p>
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
  {gallery("permission")}
</section>

<section>
  <div class="sec-head"><div class="num">Chapter 5 · Dec 12 13:40–15:05</div>
  <h2>When to steer matters as much as how</h2>
  <p><b>Always-on guidance</b> adds the collision cost's gradient at each of the sampler's 12 steps. <b>Risk-gated guidance</b> first samples the frozen policy's chunk; only if the checker predicts penetration does it re-sample from the same starting noise with guidance, and only for that environment. <b>Best-of-8</b> draws 8 chunks and keeps the one with the least predicted penetration. It is a selection baseline, not steering.</p></div>
  <div class="panel scroll"><table>
    <thead><tr><th>Scene</th><th>Arm</th><th>First pick-place</th><th>Whole task</th><th>Knocked</th><th>Whole task vs off</th></tr></thead>
    <tbody>{''.join(arm_rows)}</tbody></table>
    <p class="legend">Clean scenes, earlier: guidance cut knocks 6 → 2 of 30 with no success gain (it stalled more picks). The stage-aware fix for that runs next.</p></div>
  <div class="cols">
    <div class="panel"><h3>Cost per decision (10 environments)</h3><table><tbody>
      <tr><td>Steering off</td><td class="n">0.34 s</td></tr>
      <tr><td>Risk-gated guidance</td><td class="n">0.37 s (p90 0.90)</td></tr>
      <tr><td>Always-on guidance</td><td class="n">0.55 s</td></tr>
      <tr><td>Best-of-8</td><td class="n">1.36 s</td></tr></tbody></table></div>
    <div class="panel"><h3>Selection vs guidance</h3><p>When the executed chunk was predicted to collide, at least one of 8 draws avoided penetration in about <b>62%</b> (neighbour) and <b>68%</b> (tower) of cases, but only about <b>40%</b> kept a 1 cm margin. Best-of-8's chosen chunk avoided penetration 54% and 74% of the time. Risk-gated guidance cleared <b>92%</b> and <b>85%</b>. Selection can only pick what the policy already samples; guidance gets beyond it.</p></div>
  </div>
  <p class="takeaway">Risk-gated guidance is the only arm that clearly helps first pick-and-place in both scene types. Best-of-8 does best on whole-task success in the tower scenes (+22 points, p = 0.04). Safe samples are about as common there as beside the neighbour, so why selection works better on towers is still open.</p>
</section>

<section>
  <div class="sec-head"><div class="num">Chapter 5b · Dec 12 20:05</div>
  <h2>Steering more often costs success</h2>
  <p>Same guidance, applied more or less often. A looser trigger (1.5 cm margin) guides about 10% of decisions instead of 5–6%. Holding guidance for 3 more decisions after a risky one adds about 3.5%. Always-on guides all of them; the stage-aware version unprotects the block under a pick target, which removed the hovering stall seen in the videos.</p></div>
  <div class="panel"><h3>First pick-and-place success: change vs steering off</h3><div class="fx">{fx_dose}</div>
  <p class="legend">Same scenes and baselines as the headline. Knocks fall in every arm (17–33 points); success does not.</p></div>
  <p class="takeaway">Knock reduction saturates at a few percent of decisions guided, and success peaks there. Beyond that, each extra intervention costs some of the policy's own competence: in later picks, in the approach to a place, or as hovering. The stage-aware fix removes one stall but doesn't turn always-on guidance into a gain.</p>
  {gallery("dose")}
</section>

<section>
  <div class="sec-head"><div class="num">Chapter 6 · Dec 12 12:40–15:10</div>
  <h2>What actually touches the neighbour, and does the checker see it?</h2>
  <p>I logged the robot's executed joints and finger opening every 5 control steps and ran the same collision checker on them. Next to the 5 mm neighbour, <b>14 of 16 knocks</b> were the open inner fingers descending into the gap; the other 2 were the carried block. In tower scenes, fingers caused 8 of 11 and the carried block 3. The arm links never caused one.</p></div>
  <div class="cols">
    <div class="panel"><h3>Checker on executed motion</h3><table><tbody>
      <tr><td>Neighbour: knocks seen within 1 cm beforehand</td><td class="n">16/16</td></tr>
      <tr><td>Tower: knocks seen within 1 cm</td><td class="n">8/11</td></tr>
      <tr><td>Tower: near misses (1.1–1.7 cm)</td><td class="n">3/11</td></tr></tbody></table>
      <p class="legend">The checker is about 1 cm optimistic, and one tower knock was indirect: the carried block pushed one block into another.</p></div>
    <div class="panel"><h3>What this implies</h3><p>A collision-free grasp beside a 5 mm gap needs the fingers closing parallel to the neighbour's face, a 90° change from closing toward it. That is a "different grasp" case in the feasibility taxonomy. I first assumed this was outside what the policy samples; the logging in Chapter 8 shows it is not (the policy already picks the parallel grasp about 60% of the time).</p></div>
  </div>
  <p class="takeaway warn">Episodes the checker never flagged still fail about 35% of the time. Those failures aren't geometric, and local collision steering won't fix them.</p>
  {gallery("checker")}
</section>

<section>
  <div class="sec-head"><div class="num">Chapter 7 · Dec 12 23:00 – Dec 13 08:15</div>
  <h2>Steering pays where the frozen policy struggles</h2>
  <p>A difficulty sweep: the neighbour's gap from 2 to 40 mm, and the tower on the path from 1 to 3 blocks high. Each level has two steering-off runs, risk-gated guidance and best-of-8, on the same 29 to 44 scenes.</p></div>
  <div class="panel"><h3>First pick-and-place success: change vs steering off, by difficulty</h3><div class="fx">{fx_sweep}</div>
  <p class="legend">Same axis as the headline (−50 to +50 points). Neighbour 5 mm and tower 2 are the earlier runs. Many tests at n = 29–44: read single green dots with care; the trend across levels is the result.</p></div>
  <div class="cols">
    <div class="panel"><h3>Prediction that failed</h3><p>I expected best-of-8 to stop working first as the gap narrowed. It does the opposite: +25 points at 2 mm (p = 0.01) and nothing at 40 mm. Even at 2 mm about half the policy's draws avoid penetration, so there is something to select.</p></div>
    <div class="panel"><h3>Noise is large</h3><p>Two steering-off runs on the same 40 scenes differed by up to 25 points (gap 10 mm). Scene identity explains little of the outcome (between-scene share 0–0.28 for neighbour levels): most failures are run-to-run, which is what online gating can reach.</p></div>
  </div>
  <p class="takeaway">The gains track headroom: about zero where the frozen policy succeeds more than 80% (tower 1, gap 40 mm) and up to +27 points where it is near 50% (tower 3). Hard scenes are not by themselves evidence that fine-tuning is needed; what matters is whether the needed behaviour is already among the policy's samples.</p>
  {gallery("sweep")}
</section>

<section>
  <div class="sec-head"><div class="num">Chapter 8 · Dec 13 05:30–12:15</div>
  <h2>Steering the grasp, not just the clearance</h2>
  <p>New logging of the executed grasp showed that the policy's grasps are bimodal: fingers closing <b>parallel</b> to the neighbour's face, or <b>toward</b> it. It picks parallel about 60% of the time at every gap. Parallel wins at narrow gaps (2 mm: 0.47 vs 0.30) and the advantage disappears by 40 mm (0.67 vs 0.76), as the geometry predicts. Neither clearance guidance nor best-of-8 changed this split.</p>
  <p><b>Grasp-mode guidance</b> adds a second trigger and cost: if the target has a neighbour within 3 cm and the predicted grasp closes toward it, re-sample with guidance that also turns the closing axis toward parallel. An <b>ablation</b> keeps the extra trigger but drops the rotation term, to separate "guide more often" from "rotate".</p></div>
  <div class="panel"><h3>First pick-and-place success: change vs steering off</h3><div class="fx">{fx_gm}</div>
  <p class="legend">First runs only. Pooled over the four gaps (160 paired scenes) grasp-mode guidance was +18 points vs steering off (p &lt; 0.001) and +11 [+1, +21] vs clearance-only guidance (p = 0.07). <b>Repeats change that:</b> with two runs of each arm at 2 and 5 mm, grasp-mode minus clearance-only is +14 points at 2 mm (p = 0.11), +1 at 5 mm, +7.5 pooled (p = 0.25). Decision latency about 1.0 s vs 0.37 s.</p></div>
  <div class="cols">
    <div class="panel"><h3>Did the grasp actually turn?</h3><table><tbody>
      <tr><td>Gap 2 mm: parallel share</td><td class="n">0.65 → 0.68</td></tr>
      <tr><td>Gap 5 mm</td><td class="n">0.62 → 0.82</td></tr>
      <tr><td>Gap 10 mm</td><td class="n">0.62 → 0.75</td></tr>
      <tr><td>Gap 20 mm</td><td class="n">0.68 → 0.85</td></tr></tbody></table>
      <p class="legend">Executed first pick, clearance-only guidance → grasp-mode guidance.</p></div>
    <div class="panel"><h3>Reading</h3><p>At 5–20 mm the grasp turns, but in the repeats that doesn't buy more success than clearance-only guidance. At 2 mm grasp-mode guidance scored 0.62 in both runs while clearance-only scored 0.45 and 0.53, so a narrow-gap benefit is possible but unproven. Run-to-run noise of 10–25 points per arm at 40 scenes is the same size as the effect.</p></div>
  </div>
  <p class="takeaway warn">Steering at inference time reliably beats steering off at narrow gaps (+13 to +21 points in both forms). Explicitly steering the grasp mode is not clearly better than clearance-only guidance. Lesson: comparing two steering variants needs at least two runs per arm or about 120 scenes.</p>
</section>

<section>
  <div class="sec-head"><div class="num">Chapter 9 · Dec 15 16:30 – 19:15</div>
  <h2>Looking for the edge of the policy's support</h2>
  <p>Every family so far stayed where steering is enough: the frozen policy already produced the right motion some of the time, and steering only made it more frequent. To find where fine-tuning is needed, I built scenes where the right motion should be absent from the policy's training data. <b>reach:D</b> moves the block to pick D cm closer to the robot than any block in the training data. Across 1,000 training scenes, blocks are always 0.39–0.65 m in front of the robot (and never closer than 0.39 m to its base). Other ToyBlocks tasks put blocks down to 0.25 m on the same table, so the arm can reach them. I shifted toward the robot, not away, because past about 0.70 m the block leaves the front camera's view, which would mix "never seen there" with "can't see it".</p></div>
  <div class="cols">
    <div class="panel"><h3>First pick-and-place success (40 paired scenes)</h3><table><tbody>
      <tr><td>Shift 6 cm, steering off (5-scene check)</td><td class="n">5 / 5</td></tr>
      <tr><td>Shift 10 cm, steering off (2 runs)</td><td class="n">0.93</td></tr>
      <tr><td>&nbsp;&nbsp;risk-gated guidance vs off</td><td class="n">+5 [0, +11], p = 0.21</td></tr>
      <tr><td>Shift 14 cm, steering off (2 runs)</td><td class="n">0.78</td></tr>
      <tr><td>&nbsp;&nbsp;risk-gated guidance vs off</td><td class="n">+2 [−11, +15], p = 0.86</td></tr>
      <tr><td>&nbsp;&nbsp;best-of-8 (baseline) vs off</td><td class="n">−2 [−9, +4], p = 0.70</td></tr>
      <tr><td>Clean scenes, steering off (reference)</td><td class="n">0.97</td></tr></tbody></table>
      <p class="legend">Whole task at 14 cm: steering off 0.57, risk-gated guidance +12 [−1, +25] (p = 0.11), best-of-8 +2 (p = 0.85). The 10 cm best-of-8 run is being redone (see below).</p></div>
    <div class="panel"><h3>Distance from the robot base is what matters</h3><table><thead><tr><th>Target distance from base (14 cm shift)</th><th class="n">n</th><th class="n">off</th><th class="n">guided</th><th class="n">best-of-8</th></tr></thead><tbody>
      <tr><td>under 0.30 m (straight ahead)</td><td class="n">21</td><td class="n">0.57</td><td class="n">0.67</td><td class="n">0.52</td></tr>
      <tr><td>0.30–0.40 m (off to the side)</td><td class="n">19</td><td class="n">1.00</td><td class="n">0.95</td><td class="n">1.00</td></tr></tbody></table>
      <p class="legend">"off" averages the two steering-off runs. Off to the side, a shifted block is still about as far from the base as training blocks, and the policy is perfect. Straight ahead it is 0.25–0.30 m away, closer than anything in training, and success falls.</p></div>
  </div>
  <div class="cols">
    <div class="panel"><h3>How it fails close to the base</h3><p>Most failures come <b>after</b> a successful pick: across the two steering-off runs, 12 of 18 failures happen during the place (10 stalls, 2 knocks), the other 6 during the pick. Picking that close folds the arm into a posture the demos never contain, and the next motion inherits it. The scene decides much of the outcome here (between-scene share 0.58, the highest of any level so far), unlike the neighbour scenes where failures were mostly run-to-run noise.</p></div>
    <div class="panel"><h3>Reading</h3><p>This is the first region where neither inference-time arm helps: best-of-8 is no better than off (0.52 vs 0.57), and guidance gains are within noise. That fits "the needed motion is not among the policy's samples". Two caveats before calling it fine-tuning territory: 21 scenes is too few, and our steering costs only avoid collisions; they do not guide reaching or the arm's posture. A fair steering test there needs a goal or posture cost.</p></div>
  </div>
  <p class="takeaway warn">Moving the target outside the sampled workspace is not by itself enough to leave the policy's support: it generalises 6–10 cm, and to the side even 14 cm. Close to the base (under 0.30 m), success drops to about 0.55 and neither guidance nor best-of-8 recovers it. That is a candidate for the "fine-tuning needed" side, pending more scenes and a reaching-aware steering cost.</p>
  <div class="panel"><h3>A mistake and its fix</h3><p>I started two small video runs alongside the sweep. The eval pipeline uses fixed network ports, so they could not start their own servers, and their client reached the sweep's scene queue. The 10 cm best-of-8 run may have lost scenes to it, so it is being redone from scratch, and the clips for this chapter are re-recorded strictly after the sweep, on separate ports. All results above finished before the clash.</p></div>
  {gallery("reach")}
</section>

<section>
  <div class="sec-head"><div class="num">Fine-tuning · Dec 16 – Jan 1</div>
  <h2>Fine-tuning on the development scenes: one matches steering beside a neighbour, none beats it</h2>
  <p>We fine-tuned the released policy on motion-planned expert demos generated in scenes with the same perturbations as the evaluation, but from different generator problems (no scene, layout or problem shared with any evaluated episode). Before training, every demo was audited: the expert's own success check does not test whether other blocks moved, so I replayed the evaluation's knock rule (2 cm / 15°) on every frame and dropped the 5–6% of demos that would have failed it, plus demos from any problem an evaluation touched. FT-Mix and FT-Clean trained for 8,000 steps (batch 16, learning rate 3e-5) from the released checkpoint with its own action normalisation, then ran on the same scenes as the steering arms, 2 repeats each.</p></div>
  <div class="grid2">
    <div class="panel"><h3>The arms</h3><table><tbody>
      <tr><td><b>FT-Mix</b></td><td>all four families: target moved, neighbour 5 mm, tower of 3, clean. 369 demos, 273k samples, 0.47 passes over the data</td></tr>
      <tr><td><b>FT-Clean</b></td><td>clean scenes only, same step budget. 97 demos, 79k samples, 1.6 passes</td></tr>
      <tr><td><b>FT-Adjacent</b></td><td>neighbour 5 mm only, no clean replay; specialist arm, 121 demos, 83k samples, 16,000 steps (3.1 passes), evaluated at 2k / 4k / 8k / 16k</td></tr>
      <tr><td><b>FT-Adj+Clean</b></td><td>the neighbour demos plus the clean demos (218 in total), 16,000 steps, evaluated at 8k / 16k</td></tr>
    </tbody></table></div>
    <div class="panel"><h3>Same action range for everyone</h3><p>21–24% of the expert's motions fall outside the joint range the released policy was normalised to (1% for the released data). The policy server clips every command to that range, so frozen, steered and fine-tuned arms all act in the same box. A fine-tune with a wider range is a separate, later experiment.</p></div>
  </div>
  <div class="panel"><h3>First pick-and-place success: change vs the frozen policy</h3><div class="fx">{ft_fx("skill1")}</div>
  <p class="legend">Paired by scene against the mean of the two frozen runs; repeats are averaged per scene and the number of runs is given per row. 60 clean, 40 near-base, 40 neighbour and 31 tower scenes. Dot = change in points, line = 95% bootstrap interval, not corrected for multiple tests.</p></div>
  <div class="panel"><h3>Whole task success: change vs the frozen policy</h3><div class="fx">{ft_fx("task")}</div></div>
  <div class="panel"><h3>How each arm fails</h3><table><thead><tr><th>Scenes</th><th>Arm</th><th class="n">episodes</th><th class="n">success</th><th class="n">knocked a block</th><th class="n">timed out</th></tr></thead><tbody>{fail_mix()}</tbody></table>
  <p class="legend">Whole-task outcome over all runs of each arm. Steering removes knocks; FT-Mix times out more often than the frozen policy on every scene type, and FT-Clean and the specialist mostly fail near the base by timing out.</p></div>
  <div class="panel"><h3>The specialist while it trains: first pick-and-place success (%)</h3>
  <div class="tscroll"><table><thead><tr><th>Scenes</th><th class="n">Frozen</th><th class="n">2k steps</th><th class="n">4k</th><th class="n">8k</th><th class="n">16k</th></tr></thead><tbody>{ft_curve()}</tbody></table></div>
  <p class="legend">FT-Adjacent, steering off, paired by scene with the frozen policy. * = 95% interval of the change excludes zero (not corrected for multiple tests). 8k and 16k are the mean of 2 runs, 2k and 4k are single runs. The learning rate falls over the full 16k steps, so 2k–8k are snapshots from the middle of training, and averaging the weights over training recovers only a little of the 8k drop (within noise), so the drop is mostly real. Only the 16k column is a finished model.</p></div>
  <div class="panel"><h3>Steering on top of fine-tuned models: first pick-and-place success (%)</h3>
  <div class="tscroll"><table><thead><tr><th>Scenes</th><th>Model</th><th class="n">scenes</th><th class="n">steering off</th><th class="n">steering on</th><th class="n">change</th></tr></thead><tbody>{ft_steer()}</tbody></table></div>
  <p class="legend">Same checkpoint with and without risk-gated guidance. * as above. Neighbour and tower rows are 2 runs with steering on, except the blends (1 run); for the fine-tuned models the near-base and clean rows are 1 run, and frozen + guidance on clean is 1 run.</p></div>
  <p class="takeaway">With repeats in, the specialist (neighbour scenes only, 16k steps) gains 10 points on its own scenes, which is within noise, and loses 29 points when the target moves 14 cm (p = 0.001, seen in both runs). Steering the frozen policy gains 18 points on neighbour scenes and 26 on towers, and costs nothing measurable on clean or moved-target scenes.</p>
  <p class="takeaway">Steering still works after fine-tuning. On FT-Clean it adds 18 points on neighbour scenes (p = 0.01) and 18 on towers (p = 0.06), about what it adds to the frozen policy. <b>The neighbour + clean model is the first fine-tune with a clear gain on these scenes; it did not show up on the fresh scenes.</b> FT-Adj+Clean gains 21 points on neighbour scenes (p = 0.005), level with steering (+18), and keeps its clean-scene success (84% vs 82%). It still loses 15 points when the target moves (p = 0.02), about half the specialist's loss. Compared directly with the specialist, it is 14 points better on moved targets (p = 0.04) and 11 better on neighbour scenes (p = 0.14, within noise). It also had nearly twice as many demos, so "clean scenes" and "more data" are not separated here.</p>
  <p class="takeaway">No fine-tune plus steering is measurably better than the frozen policy plus steering on any scene type. The closest is FT-Adj+Clean plus steering on neighbour scenes: 75% in both runs against 60% (+15, p = 0.10), but on the whole task the two are level (54% vs 53%). On moved targets, steering did not repair the losses of FT-Clean, the specialist or FT-Adj+Clean (60% with steering, 62% without). Steering only avoids collisions; it cannot restore reach that fine-tuning lost.</p>
  <p class="takeaway warn">Limits: one training run per model, so a different seed could behave differently; 31–60 scenes per type; many comparisons, none corrected. The scenes are also less varied than their number suggests: the 40 neighbour scenes are different layouts of only 4 stacking goals, the towers of 5, the moved targets of 4 and the clean scenes of 8. The intervals say how sure we are about new layouts of these goals, not about new goals. A correction too: an earlier version reported +14 for steering FT-Mix on neighbour scenes from one run. With two runs it is +6, within noise.</p>
  <div class="panel"><h3>Blending the specialist back into the released policy: first pick-and-place success (%)</h3>
  <div class="tscroll"><table><thead><tr><th>Scenes</th><th class="n">Released (0%)</th><th class="n">25% blend</th><th class="n">50%</th><th class="n">75%</th><th class="n">Specialist (100%)</th></tr></thead><tbody>{ft_blend()}</tbody></table></div>
  <p class="legend">A blend averages the two policies' weights; no extra training. Steering off. * = 95% interval of the change vs the released policy excludes zero. Blends are <b>1 run each</b>; the other columns are 2 runs.</p></div>
  <p class="takeaway warn">Not confirmed. The 25% blend looked best here, but it was the best of three, picked on the scenes it was scored on, from one run. On fresh scenes it gains 1 point on neighbour and tower scenes together. It does avoid the specialist’s losses there.</p>
  {gallery("ft")}
  <div class="panel"><h3>A mistake and its fix</h3><p>On Dec 16 at 17:59 the GPU fell off the bus during FT-Adjacent training (kernel error Xid 79, reboot required). My queue did not notice: each later evaluation "finished" in seconds with no episodes, and nothing ran for a day. The queue now checks the GPU before every step and refuses to continue when a run produces no episodes, and it resumes itself after the reboot.</p></div>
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
    <li><span><span class="tag ok">done</span></span><span><b>Steering arms</b> on neighbour and tower scenes: risk-gated guidance +17 points first pick-and-place in both; best-of-8 +22 whole task on towers.</span></li>
    <li><span><span class="tag ok">done</span></span><span><b>Checker validated on executed motion</b>: 24/27 knocks seen within 1 cm; fingers cause most.</span></li>
    <li><span><span class="tag ok">done</span></span><span><b>On-top scenes</b>: movable 17/30 whole task; protected blocker: planner abstains 30/30.</span></li>
    <li><span><span class="tag ok">done</span></span><span><b>Videos</b>: always-on guidance hovers beside a protected support block; stage-aware fix removes it but brings no net gain.</span></li>
    <li><span><span class="tag ok">done</span></span><span><b>Dose-response</b>: success peaks at the risk-gated dose (5–6% of decisions).</span></li>
    <li><span><span class="tag ok">done</span></span><span><b>Second platform prepared</b>: LIBERO + pi0.5 installed and checked on CPU; GPU checks after the sweep.</span></li>
    <li><span><span class="tag ok">done</span></span><span><b>Difficulty sweep</b>: gains track headroom (0 at easy levels, up to +27 points at tower 3); best-of-8 helps most at the narrowest gap.</span></li>
    <li><span><span class="tag part">mixed</span></span><span><b>Grasp-mode guidance</b>: turns the grasp at 5–20 mm, but with repeats it is not clearly better than clearance-only guidance (+7.5 points, p = 0.25); possible benefit at 2 mm only.</span></li>
    <li><span><span class="tag part">running</span></span><span><b>Target outside the training workspace</b>: generalises 6–10 cm; below 0.30 m from the base success drops to ~0.55 and neither steering nor best-of-8 helps (21 scenes). 6 cm and 0 cm levels still running.</span></li>
    <li><span><span class="tag ok">done</span></span><span><b>Fine-tune data audit</b>: expert success ≠ no knock (5–6% of demos knock, dropped); perturbations verified to 0.6 mm; tower leakage found and fixed; untouched final hold-out of 80 scenes frozen.</span></li>
    <li><span><span class="tag part">mixed</span></span><span><b>FT-Mix and FT-Clean</b> (2 runs each): neither clearly beats the frozen policy on perturbed scenes; FT-Clean +11 points on clean, −21 near the base.</span></li>
    <li><span><span class="tag ok">done</span></span><span><b>FT-Adjacent specialist at 16k steps</b>, repeated, steering off and on: +10 on its own neighbour scenes (within noise), −29 with the target moved 14 cm.</span></li>
    <li><span><span class="tag ok">done</span></span><span><b>Steering on top of every fine-tune</b>: still helps on neighbour and tower scenes for FT-Clean and the specialist, never repairs the moved-target loss. FT-Adj+Clean plus steering reaches 75% on neighbour scenes (2 runs), not measurably above frozen plus steering (60%).</span></li>
    <li><span><span class="tag ok">done</span></span><span><b>Neighbour + clean demos</b> (FT-Adj+Clean, 16k steps, 2 runs): +21 on neighbour scenes, no loss on clean scenes, −15 with the target moved 14 cm.</span></li>
    <li><span><span class="tag no">not confirmed</span></span><span><b>Blending the specialist with the released policy</b>: the 25% blend avoids the specialist’s losses but shows no gain on fresh neighbour and tower scenes (+1).</span></li>
  </ul></div>
  <div class="panel"><h3>What comes next</h3><ul class="plain">
    <li>Second runs on the fresh scenes for steering and the fine-tuned models (queued; decided after seeing the first results), and of the blends on the development scenes (running).</li>
    <li>Find out why steered runs time out instead of succeeding, using development scenes only.</li>
    <li>Then fine-tune on the robot's own steered successes, and test an unseen combination (neighbour clutter plus a moved target).</li>
    <li>A reaching/posture-aware steering cost for the near-base scenes.</li>
  </ul></div>
  <p class="legend">Code: steering/steer_vs_ft/ on branch research/steer-vs-ft, pushed to the fork (chu-json/BEHAVIOR-1K).</p>
</section>

<section>
  <div class="sec-head"><div class="num">All results</div><h2>Every condition and arm in one table</h2>
  <p>Success rate in percent for each scene condition and arm. Small number = change vs the frozen policy on the same scenes, in points; <b>*</b> and colour = the 95% bootstrap interval excludes zero (green better, red worse); grey = within noise. Repeats are averaged per scene; frozen is the mean of its steering-off repeats. "—" = not run. Best-of-8 is a selection baseline, not steering. Fine-tuned cells are the mean of 2 runs; risk-gated guidance on the 60 clean scenes is 1 run.</p></div>
  <div class="panel"><h3>First pick-and-place success (%)</h3>{all_table("skill1")}</div>
  <div class="panel"><h3>Whole-task success (%)</h3>{all_table("task")}</div>
</section>
</div>
"""
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(html)
    print(OUT)


if __name__ == "__main__":
    main()
