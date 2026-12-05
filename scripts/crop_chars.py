"""Découpe des caractères de plaques pour entraîner le CNN.

Étape 1 - découper (à partir de l'export Roboflow YOLOv8, ou de weights/plate.pt) :
    python scripts/crop_chars.py crop data/roboflow data/chars_raw
    python scripts/crop_chars.py crop data/frames data/chars_raw --weights weights/plate.pt

  -> data/chars_raw/plates/<id>.jpg      une image par plaque (pour la lire)
     data/chars_raw/chars/<id>_<k>.png   ses caractères, de gauche à droite
     data/chars_raw/plates.csv           une ligne par plaque, colonne "texte" vide

Étape 2 - ouvrir plates.csv et taper le texte de chaque plaque, ex. "123 TUN 4567".
    Laisser vide (ou "x") une plaque illisible ou mal découpée : elle est ignorée.

Étape 3 - ranger dans data/chars/{train,val,test}/{0..9,tunis}/, découpage PAR VIDÉO :
    python scripts/crop_chars.py sort data/chars_raw data/chars
"""
import argparse
import csv
import random
import re
import shutil
import sys
from collections import Counter
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from radar.plate import CLASSES, segment  # même découpage qu'à l'inférence

IMAGES = {".jpg", ".jpeg", ".png", ".bmp"}
PAD = 0.08   # marge autour de la plaque : segment() rejette les blocs trop hauts


def video_of(stem):
    """'clip3_000120_jpg.rf.ab12' -> 'clip3' (nom donné par extract_frames.py)."""
    stem = re.sub(r"_(jpe?g|png)\.rf\..*$", "", stem)   # suffixe ajouté par Roboflow
    m = re.match(r"^(.*)_\d{6}$", stem)
    return m.group(1) if m else stem


def boxes_from_label(txt, w, h):
    """Fichier YOLO (boîte ou polygone) -> boîtes en pixels."""
    out = []
    if not txt.exists():
        return out
    for line in txt.read_text().splitlines():
        v = [float(x) for x in line.split()[1:]]
        if len(v) == 4:
            cx, cy, bw, bh = v
            out.append([(cx - bw / 2) * w, (cy - bh / 2) * h, (cx + bw / 2) * w, (cy + bh / 2) * h])
        elif len(v) >= 6:
            xs, ys = v[0::2], v[1::2]
            out.append([min(xs) * w, min(ys) * h, max(xs) * w, max(ys) * h])
    return out


def crop(a):
    src, out = Path(a.src), Path(a.out)
    (out / "plates").mkdir(parents=True, exist_ok=True)
    (out / "chars").mkdir(exist_ok=True)
    model = None
    if a.weights:
        from ultralytics import YOLO
        model = YOLO(a.weights)

    rows, n_img = [], 0
    for f in sorted(p for p in src.rglob("*") if p.suffix.lower() in IMAGES):
        img = cv2.imread(str(f))
        if img is None:
            continue
        h, w = img.shape[:2]
        if model:
            r = model(img, conf=a.conf, verbose=False)[0].boxes
            boxes = r.xyxy.tolist()
        else:
            boxes = boxes_from_label(f.parent.parent / "labels" / (f.stem + ".txt"), w, h)
        n_img += 1
        for j, (x1, y1, x2, y2) in enumerate(boxes):
            px, py = (x2 - x1) * PAD, (y2 - y1) * PAD
            x1, y1 = max(0, int(x1 - px)), max(0, int(y1 - py))
            x2, y2 = min(w, int(x2 + px)), min(h, int(y2 + py))
            if x2 - x1 < 20 or y2 - y1 < 8:
                continue
            plate = img[y1:y2, x1:x2]
            chars = segment(plate)
            pid = f"{f.stem}_{j}"
            cv2.imwrite(str(out / "plates" / f"{pid}.jpg"), plate)
            for k, c in enumerate(chars):
                cv2.imwrite(str(out / "chars" / f"{pid}_{k}.png"), c)
            rows.append([pid, video_of(f.stem), len(chars), ""])

    with open(out / "plates.csv", "w", newline="", encoding="utf-8") as fh:
        wr = csv.writer(fh)
        wr.writerow(["plaque_id", "video", "nb_caracteres", "texte"])
        wr.writerows(rows)
    print(f"{n_img} images, {len(rows)} plaques, "
          f"{sum(r[2] for r in rows)} caractères -> {out}")
    print(f"Remplir la colonne 'texte' de {out / 'plates.csv'}, puis lancer 'sort'.")


def tokens(text):
    """'123 TUN 4567' -> ['1','2','3','tunis','4','5','6','7'] ; None si invalide."""
    t = text.strip().upper()
    m = re.fullmatch(r"(\d{1,3})\s*(TUN|TN|TUNIS|تونس)\s*(\d{1,4})", t)
    if not m:
        return None
    return list(m.group(1)) + ["tunis"] + list(m.group(3))


def split_videos(videos, seed):
    """Vidéos -> train/val/test (~70/15/15). Une vidéo n'est jamais dans deux parties."""
    v = sorted(videos)
    random.Random(seed).shuffle(v)
    if len(v) < 3:
        print(f"ATTENTION : seulement {len(v)} vidéo(s), il en faut au moins 3 "
              "pour un vrai découpage par vidéo. Tout va dans train.")
        return {x: "train" for x in v}
    n_val = n_test = max(1, round(len(v) * 0.15))
    parts = ["val"] * n_val + ["test"] * n_test + ["train"] * (len(v) - n_val - n_test)
    return dict(zip(v, parts))


def sort(a):
    raw, out = Path(a.raw), Path(a.out)
    rows = list(csv.DictReader(open(raw / "plates.csv", encoding="utf-8")))
    todo, skipped, mismatch = [], 0, []
    for r in rows:
        if r["texte"].strip().lower() in ("", "x"):
            skipped += 1
            continue
        tk = tokens(r["texte"])
        if tk is None or len(tk) != int(r["nb_caracteres"]):
            mismatch.append(r["plaque_id"])
            continue
        todo.append((r, tk))

    split = split_videos({r["video"] for r, _ in todo}, a.seed)
    for part in ("train", "val", "test"):
        for c in CLASSES:
            (out / part / c).mkdir(parents=True, exist_ok=True)
    count = Counter()
    for r, tk in todo:
        part = split[r["video"]]
        for k, label in enumerate(tk):
            name = f"{r['plaque_id']}_{k}.png"
            shutil.copy2(raw / "chars" / name, out / part / label / name)
            count[part, label] += 1

    print(f"{len(todo)} plaques rangées, {skipped} ignorées (vides), "
          f"{len(mismatch)} rejetées (texte invalide ou nombre de caractères différent).")
    if mismatch:
        print("  à vérifier :", ", ".join(mismatch[:20]) + (" ..." if len(mismatch) > 20 else ""))
    print("vidéos :", {p: sorted(v for v, s in split.items() if s == p) for p in ("train", "val", "test")})
    print("classe   " + " ".join(f"{p:>6}" for p in ("train", "val", "test")))
    for c in CLASSES:
        print(f"{c:<8} " + " ".join(f"{count[p, c]:>6}" for p in ("train", "val", "test")))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("crop", help="découper les caractères des plaques")
    c.add_argument("src", help="export Roboflow (images/ + labels/) ou dossier d'images")
    c.add_argument("out", nargs="?", default="data/chars_raw")
    c.add_argument("--weights", help="détecter les plaques avec ce YOLO au lieu des labels")
    c.add_argument("--conf", type=float, default=0.4)
    s = sub.add_parser("sort", help="ranger les caractères étiquetés par classe et par vidéo")
    s.add_argument("raw", nargs="?", default="data/chars_raw")
    s.add_argument("out", nargs="?", default="data/chars")
    s.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    crop(a) if a.cmd == "crop" else sort(a)
