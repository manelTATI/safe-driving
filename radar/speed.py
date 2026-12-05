"""Vitesse : homographie image -> sol (mètres), puis distance / temps."""
from collections import defaultdict, deque

import cv2
import numpy as np


class SpeedEstimator:
    def __init__(self, image_points, world_points, window_s=0.5):
        self.H, _ = cv2.findHomography(np.float32(image_points), np.float32(world_points))
        self.window_s = window_s
        self.zone = np.float32(image_points)
        self.history = defaultdict(deque)   # id -> (t, x_m, y_m)

    def to_world(self, point):
        return cv2.perspectiveTransform(np.float32([[point]]), self.H)[0, 0]

    def update(self, track_id, box, t):
        """box = (x1,y1,x2,y2). Retourne la vitesse en km/h, ou None."""
        foot = (float(box[0] + box[2]) / 2, float(box[3]))   # point de contact au sol
        if cv2.pointPolygonTest(self.zone, foot, False) < 0:  # hors zone calibrée
            self.history.pop(track_id, None)
            return None
        h = self.history[track_id]
        h.append((t, *self.to_world(foot)))
        while len(h) > 2 and t - h[1][0] >= self.window_s:
            h.popleft()
        dt = h[-1][0] - h[0][0]
        if dt < self.window_s * 0.9:
            return None
        dist = np.hypot(h[-1][1] - h[0][1], h[-1][2] - h[0][2])
        return float(dist / dt * 3.6)
