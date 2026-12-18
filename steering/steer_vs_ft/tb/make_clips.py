"""Annotated example clips from runs recorded with --save-sensor-obs-video (queue_video.sh).
  make_clips.py OUT_DIR RUN:EP:SCENE:ARM [...]     (EP = dataset episode index)
Each clip: title band (scene, arm, episode, outcome), the policy's camera views, and a timeline under the video:
orange = decisions where steering changed the chunk (guided / selected a different draw), red tick = knock detected
by the collision monitor, white cursor = now. Played at 2x. Frames = control steps (25 Hz); each decision covers the
next 25 steps (timing of steered spans is approximate when a chunk is cut short by a new high-level step).
"""
import glob
import os
import json
import subprocess
import sys
from pathlib import Path

import cv2
import imageio_ffmpeg
import numpy as np

RUNS = Path("/home/behavior/ext/toyblocks/runs")
W = 960
STEPS_PER_CALL = 25


def episode(run, ep):
    for f in sorted((RUNS / run).rglob("eval_episodes.json")):
        rows = json.load(open(f))
        rows = rows if isinstance(rows, list) else rows.get("episodes", [])
        for r in rows:
            if int(r["source_dataset_episode_idx"]) == ep:
                v = f.parent / "sensor_obs_videos" / f"env{r['sim_env_idx']}_episode_{r['episode_idx_for_sim_env']:04d}.mp4"
                if v.exists():
                    return r, v
    raise KeyError(f"{run} ep {ep}")


def steered_calls(run, ep):
    """per decision for this episode: True if steering changed the executed chunk."""
    out = []
    f = RUNS / run / "steer.jsonl"
    if not f.exists():
        return out
    for line in open(f):
        e = json.loads(line)
        for i, (env_ep) in enumerate(e.get("ep", [])):
            if env_ep != ep:
                continue
            if e["mode"].startswith("adaptive"):
                s = bool(e["risky"][i])
            elif e["mode"] == "bon":
                s = int(e["picked"][i]) != 0
            elif "guide" in e["mode"]:
                s = True
            else:
                s = False
            out.append(s)
    return out


def knocks(run, ep):
    f = RUNS / run / "exec.jsonl"
    if not f.exists():
        return []
    return sorted({int(r["n"]) for r in map(json.loads, open(f)) if r.get("ep") == ep and r.get("knock")})


def lang_track(run, ep, r, T):
    """per frame: the language input the policy is receiving = HL skill word (+ target heatmap block).
    exec.jsonl gives the skill verb at each logged control step; targets follow the planned sub-goal order."""
    f = RUNS / run / "exec.jsonl"
    rows = sorted([(int(x["n"]), x.get("verb")) for x in map(json.loads, open(f)) if x.get("ep") == ep and x.get("verb")]) if f.exists() else []
    sg = list(r.get("sub_goals") or [])
    out, k, prev, cur = [], -1, None, ""
    j = 0
    for t in range(T):
        while j < len(rows) and rows[j][0] <= t:
            v = rows[j][1]
            if v != prev:
                k += 1
                prev = v
                g = sg[k] if k < len(sg) else ""
                if g.startswith("place") and " on " in g:
                    tgt = "destination " + g.split(" on ", 1)[1] + f" (carrying {g.split()[1]})"
                else:
                    tgt = g.split(" ", 1)[1] if " " in g else ""
                cur = f'"{v}"' + (f" + target heatmap on {tgt}" if tgt else "")
            j += 1
        out.append(cur)
    return out


def outcome(r):
    sg = list(zip(r.get("sub_goals") or [], r.get("sub_goal_success") or []))
    done = sum(1 for _, s in sg if s)
    if r.get("success_once") and not r.get("collision"):
        return "SUCCESS", (90, 200, 90)
    fail = next((g for g, s in sg if not s), None)
    why = "knocked a block" if r.get("collision") else "timed out"
    return f"FAILED: {why}" + (f" during '{fail}'" if fail else "") + f" ({done} step{'' if done == 1 else 's'} done)", (80, 80, 230)


def put(img, txt, xy, scale, col, thick=1):
    cv2.putText(img, txt, xy, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), thick + 2, cv2.LINE_AA)
    cv2.putText(img, txt, xy, cv2.FONT_HERSHEY_SIMPLEX, scale, col, thick, cv2.LINE_AA)


def clip(out, run, ep, scene, arm):
    r, vid = episode(run, ep)
    cap = cv2.VideoCapture(str(vid))
    frames = []
    while True:
        ok, fr = cap.read()
        if not ok:
            break
        frames.append(fr)
    T = len(frames)
    h = int(frames[0].shape[0] * W / frames[0].shape[1])
    steer = steered_calls(run, ep)
    kn = [k for k in knocks(run, ep) if k < T]
    res, rcol = outcome(r)
    task = "Task: " + r["prompt"]
    lang = lang_track(run, ep, r, T)
    ff = subprocess.Popen([imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24",
                           "-s", f"{W}x{h + 162}", "-r", "25", "-i", "-", "-c:v", "libx264", "-preset", "slow", "-crf", "30",
                           "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(out)], stdin=subprocess.PIPE)
    bar = np.full((22, W, 3), 40, np.uint8)
    for k, s in enumerate(steer):
        if s:
            a, b = int(W * k * STEPS_PER_CALL / T), int(W * min(T, (k + 1) * STEPS_PER_CALL) / T)
            bar[:, a:max(a + 1, b)] = (0, 140, 255)
    for k in kn:
        x = int(W * k / T)
        bar[:, max(0, x - 1):x + 2] = (40, 40, 230)
    for t in range(0, T, 2):  # 2x speed
        img = np.zeros((h + 162, W, 3), np.uint8)
        img[:] = (24, 24, 24)
        put(img, f"{scene}  |  {arm}", (10, 24), 0.62, (255, 255, 255), 1)
        cut = task.rfind(" ", 0, 120) if len(task) > 120 else len(task)
        put(img, task[:cut], (10, 44), 0.42, (200, 200, 200))
        put(img, task[cut:].strip()[:120], (10, 62), 0.42, (200, 200, 200))
        put(img, "Language input now: " + (lang[t] or "-"), (10, 84), 0.45, (120, 220, 255))
        img[90:90 + h] = cv2.resize(frames[t], (W, h), interpolation=cv2.INTER_AREA)
        y = 90 + h
        b = bar.copy()
        x = int(W * t / T)
        b[:, max(0, x - 1):x + 1] = 255
        img[y + 2:y + 24] = b
        k_now = any(t >= k for k in kn)
        put(img, f"ep {ep}   t={t / 25:4.1f}s   " + ("KNOCK" if k_now else ""), (10, y + 40), 0.45,
            (80, 80, 255) if k_now else (220, 220, 220))
        put(img, "bar: orange = steering changed the plan, red = knock", (W - 400, y + 40), 0.4, (170, 170, 170))
        if t >= T - 150:  # last ~3 s of playback
            put(img, res, (10, y + 64), 0.5, rcol, 1)
        ff.stdin.write(img.tobytes())
    ff.stdin.close()
    ff.wait()
    return {"run": run, "ep": ep, "scene": scene, "arm": arm, "outcome": res, "task": r["prompt"],
            "steps": list(r.get("sub_goals") or []), "frames": T, "steered_calls": sum(steer),
            "calls": len(steer), "knock_steps": kn, "file": out.name}


def main():
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    meta = []
    for spec in sys.argv[2:]:
        run, ep, scene, arm = spec.split(":", 3)
        name = f"{run}_ep{int(ep):03d}.mp4"
        try:
            m = clip(out / name, run, int(ep), scene, arm)
        except KeyError as e:
            print("skip", e)
            continue
        meta.append(m)
        print(json.dumps(m))
    json.dump(meta, open(out / os.environ.get("CLIPS_JSON", "clips.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
