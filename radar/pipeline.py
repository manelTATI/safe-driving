"""Vidéo -> vidéo annotée + journal CSV."""
import csv
from collections import Counter, defaultdict

import cv2
import numpy as np


def run(video, out_video, out_csv, detector, reader, speed, limit, anonymize=False):
    cap = cv2.VideoCapture(video)
    if not cap.isOpened():
        raise SystemExit(f"Impossible d'ouvrir {video}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 25
    size = (int(cap.get(3)), int(cap.get(4)))
    writer = cv2.VideoWriter(out_video, cv2.VideoWriter_fourcc(*"mp4v"), fps, size)

    plates = defaultdict(Counter)          # vote majoritaire par véhicule
    speeds = defaultdict(list)
    first_seen = {}
    i = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        t = i / fps
        clean = frame.copy()
        for tid, box, pbox in detector(frame):
            first_seen.setdefault(tid, t)
            x1, y1, x2, y2 = box
            if pbox:
                a, b, c, d = pbox
                text = reader(clean[b:d, a:c]) if reader and c > a and d > b else None
                if text:
                    plates[tid][text] += 1
                if anonymize and c > a and d > b:
                    frame[b:d, a:c] = cv2.GaussianBlur(frame[b:d, a:c], (51, 51), 0)
                cv2.rectangle(frame, (a, b), (c, d), (0, 255, 255), 2)
            v = speed.update(tid, box, t)
            if v is not None:
                speeds[tid].append(v)
            current = float(np.median(speeds[tid][-5:])) if speeds[tid] else None
            over = current is not None and current > limit
            color = (0, 0, 255) if over else (0, 255, 0)
            label = f"#{tid}"
            if plates[tid] and not anonymize:
                label += " " + plates[tid].most_common(1)[0][0]
            if current is not None:
                label += f" {current:.0f} km/h"
            if over:
                label += " EXCES"
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
            cv2.putText(frame, label, (x1, max(20, y1 - 8)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
        writer.write(frame)
        i += 1
    cap.release()
    writer.release()

    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["horodatage_s", "vehicule_id", "plaque", "vitesse_kmh", "infraction"])
        for tid, t0 in first_seen.items():
            # 90e percentile : ignore les pics dus aux boîtes instables
            v = float(np.percentile(speeds[tid], 90)) if speeds[tid] else None
            plate = plates[tid].most_common(1)[0][0] if plates[tid] else ""
            w.writerow([f"{t0:.2f}", tid, "***" if anonymize and plate else plate,
                        "" if v is None else f"{v:.1f}",
                        "exces_de_vitesse" if v is not None and v > limit else ""])
    return i
