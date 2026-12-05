import csv
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from radar.pipeline import run
from radar.plate import assemble, segment
from radar.speed import SpeedEstimator

assert assemble(list("123") + ["tunis"] + list("4567")) == "123 TUN 4567"
assert assemble(list("1234567")) is None

plate = np.zeros((100, 500, 3), np.uint8)
cv2.putText(plate, "123  4567", (10, 75), cv2.FONT_HERSHEY_SIMPLEX, 2, (255, 255, 255), 4)
assert len(segment(plate)) == 7, len(segment(plate))

# 100 px = 10 m ; véhicule à 100 px/s = 36 km/h
square = [[0, 0], [1000, 0], [1000, 1000], [0, 1000]]
world = [[0, 0], [100, 0], [100, 100], [0, 100]]
d = Path(tempfile.mkdtemp())
w = cv2.VideoWriter(str(d / "in.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 25, (640, 480))
for _ in range(50):
    w.write(np.zeros((480, 640, 3), np.uint8))
w.release()
n = [0]


def fake_detector(frame):
    x = 50 + 4 * n[0]
    n[0] += 1
    return [(1, [x, 200, x + 80, 260], None)]


frames = run(str(d / "in.mp4"), str(d / "out.mp4"), str(d / "log.csv"), fake_detector,
             None, SpeedEstimator(square, world), 30)
row = list(csv.DictReader(open(d / "log.csv")))[0]
assert frames == 50 and (d / "out.mp4").stat().st_size > 0
assert abs(float(row["vitesse_kmh"]) - 36) < 1, row
assert row["infraction"] == "exces_de_vitesse"
print("OK", row)
