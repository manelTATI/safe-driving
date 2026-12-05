"""Segmentation des caractères et assemblage de la plaque (série TUN numéro)."""
import cv2
import numpy as np

CLASSES = [str(i) for i in range(10)] + ["tunis"]
SIZE = 32


def binarize(plate):
    g = cv2.cvtColor(plate, cv2.COLOR_BGR2GRAY)
    g = cv2.resize(g, (int(g.shape[1] * 96 / g.shape[0]), 96), interpolation=cv2.INTER_CUBIC)
    g = cv2.createCLAHE(2.0, (8, 8)).apply(g)
    _, b = cv2.threshold(g, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return cv2.bitwise_not(b) if b.mean() > 127 else b   # caractères en blanc


def normalize_char(img):
    """Recadrage carré SIZE x SIZE. Même fonction à l'entraînement et à l'inférence."""
    h, w = img.shape
    s = max(h, w) + 4
    canvas = np.zeros((s, s), np.uint8)
    y, x = (s - h) // 2, (s - w) // 2
    canvas[y:y + h, x:x + w] = img
    return cv2.resize(canvas, (SIZE, SIZE), interpolation=cv2.INTER_AREA)


def segment(plate):
    b = binarize(plate)
    n, _, stats, _ = cv2.connectedComponentsWithStats(b)
    boxes = []
    for x, y, w, h, area in stats[1:n]:
        if area >= 30 and h < 0.95 * b.shape[0] and w < 0.4 * b.shape[1]:
            boxes.append([x, y, x + w, y + h])
    if not boxes:
        return []
    tall = max(c[3] - c[1] for c in boxes)
    merged = []
    for c in sorted(boxes):
        if merged:
            p = merged[-1]
            gap = c[0] - p[2]
            short = min(c[3] - c[1], p[3] - p[1]) < 0.75 * tall
            # points et fragments du mot arabe : on fusionne (seuils à ajuster)
            if gap <= 0 or (short and gap < 0.2 * tall):
                merged[-1] = [min(p[0], c[0]), min(p[1], c[1]), max(p[2], c[2]), max(p[3], c[3])]
                continue
        merged.append(list(c))
    return [normalize_char(b[y1:y2, x1:x2]) for x1, y1, x2, y2 in merged
            if y2 - y1 > 0.3 * tall]


def assemble(labels):
    """['1','2','3','tunis','4','5','6','7'] -> '123 TUN 4567' ; None si format invalide."""
    if labels.count("tunis") != 1:
        return None
    i = labels.index("tunis")
    left, right = "".join(labels[:i]), "".join(labels[i + 1:])
    if 1 <= len(left) <= 3 and 1 <= len(right) <= 4:
        return f"{left} TUN {right}"
    return None
