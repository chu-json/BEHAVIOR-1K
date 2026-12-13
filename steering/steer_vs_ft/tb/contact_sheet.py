"""Contact sheet (grid of evenly spaced frames) for a run's episode video.
  contact_sheet.py RUN EPISODE_ID OUT.png [N=12]"""
import json
import sys
from pathlib import Path

import cv2
import numpy as np

run, ep, out = sys.argv[1:4]
N = int(sys.argv[4]) if len(sys.argv) > 4 else 12
R = Path("/home/behavior/ext/toyblocks/runs") / run
vp = None
for f in R.rglob("eval_episodes.json"):
    for e in json.load(open(f)):
        if e["source_dataset_episode_id"].split("__")[0] == ep:
            vp = e["video_path"]
cap = cv2.VideoCapture(vp)
n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
fr = []
for t in np.linspace(0, n - 1, N).astype(int):
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(t))
    ok, im = cap.read()
    if ok:
        im = cv2.putText(im, f"{t}/{n}", (5, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        fr.append(cv2.resize(im, None, fx=0.6, fy=0.6))
h, w = fr[0].shape[:2]
cols = 2
rows = [np.hstack(fr[i:i + cols] + [np.zeros_like(fr[0])] * (cols - len(fr[i:i + cols]))) for i in range(0, len(fr), cols)]
cv2.imwrite(out, np.vstack(rows))
print(vp, n, "frames", w, "x", h)
