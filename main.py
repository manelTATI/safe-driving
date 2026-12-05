import argparse
import time

import yaml

from radar.cnn import PlateReader
from radar.detector import Detector
from radar.pipeline import run
from radar.speed import SpeedEstimator

p = argparse.ArgumentParser(description="Safe Driving Radar")
p.add_argument("video")
p.add_argument("--out", default="annotee.mp4")
p.add_argument("--csv", default="journal.csv")
p.add_argument("--config", default="config.yaml")
p.add_argument("--anonymize", action="store_true", help="floute les plaques")
a = p.parse_args()
cfg = yaml.safe_load(open(a.config, encoding="utf-8"))
cal = cfg["calibration"]

start = time.time()
n = run(a.video, a.out, a.csv,
        Detector(cfg["vehicle_weights"], cfg["plate_weights"]),
        PlateReader(cfg["cnn_weights"]),
        SpeedEstimator(cal["image_points"], cal["world_points"], cfg["speed_window_s"]),
        cfg["speed_limit_kmh"], a.anonymize)
print(f"{n} images, {n / (time.time() - start):.1f} fps")
