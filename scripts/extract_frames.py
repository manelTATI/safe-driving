"""python scripts/extract_frames.py videos/ data/frames --every 10"""
import argparse
from pathlib import Path

import cv2

p = argparse.ArgumentParser()
p.add_argument("videos")
p.add_argument("out")
p.add_argument("--every", type=int, default=10)
a = p.parse_args()
for v in sorted(Path(a.videos).glob("*")):
    cap, i = cv2.VideoCapture(str(v)), 0
    d = Path(a.out, v.stem)          # un dossier par vidéo : découpage sans fuite
    d.mkdir(parents=True, exist_ok=True)
    while True:
        ok, f = cap.read()
        if not ok:
            break
        if i % a.every == 0:
            cv2.imwrite(str(d / f"{v.stem}_{i:06d}.jpg"), f)
        i += 1
