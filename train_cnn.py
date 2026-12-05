"""Entraînement from scratch. Données : data/chars/{train,val,test}/{0..9,tunis}/*.png
(caractères blancs sur fond noir, recadrés). Découper train/val/test PAR VIDÉO."""
import argparse
from pathlib import Path

import cv2
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

from radar.cnn import CharCNN
from radar.plate import CLASSES, normalize_char


class Chars(Dataset):
    def __init__(self, root, augment=False):
        self.items = [(f, i) for i, c in enumerate(CLASSES)
                      for f in sorted(Path(root, c).glob("*.png"))]
        if not self.items:
            raise SystemExit(f"Aucune image dans {root}")
        self.augment = augment

    def __len__(self):
        return len(self.items)

    def __getitem__(self, k):
        f, y = self.items[k]
        x = normalize_char(cv2.imread(str(f), cv2.IMREAD_GRAYSCALE))
        if self.augment:   # pas de miroir : il changerait le caractère
            M = cv2.getRotationMatrix2D((16, 16), np.random.uniform(-10, 10),
                                        np.random.uniform(0.85, 1.1))
            M[:, 2] += np.random.uniform(-2, 2, 2)
            x = cv2.warpAffine(x, M, (32, 32))
            if np.random.rand() < 0.3:
                x = cv2.GaussianBlur(x, (3, 3), 0)
        return torch.from_numpy(x.copy()).float().unsqueeze(0) / 255, y


def evaluate(model, loader, device):
    cm = np.zeros((len(CLASSES), len(CLASSES)), int)
    model.eval()
    with torch.no_grad():
        for x, y in loader:
            for t, p in zip(y.tolist(), model(x.to(device)).argmax(1).tolist()):
                cm[t, p] += 1
    return cm.trace() / cm.sum(), cm


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/chars")
    ap.add_argument("--epochs", type=int, default=30)
    a = ap.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    train = DataLoader(Chars(f"{a.data}/train", True), 64, shuffle=True)
    val = DataLoader(Chars(f"{a.data}/val"), 128)
    test = DataLoader(Chars(f"{a.data}/test"), 128)
    model = CharCNN().to(device)
    opt = torch.optim.Adam(model.parameters(), 1e-3, weight_decay=1e-4)
    loss_fn = nn.CrossEntropyLoss()
    Path("weights").mkdir(exist_ok=True)
    best = -1
    for e in range(a.epochs):
        model.train()
        for x, y in train:
            opt.zero_grad()
            loss = loss_fn(model(x.to(device)), y.to(device))
            loss.backward()
            opt.step()
        acc, _ = evaluate(model, val, device)
        print(f"epoch {e + 1}: loss {loss.item():.3f} val_acc {acc:.4f}")
        if acc > best:
            best = acc
            torch.save(model.state_dict(), "weights/chars_cnn.pt")
    model.load_state_dict(torch.load("weights/chars_cnn.pt", map_location=device))
    acc, cm = evaluate(model, test, device)
    print(f"test_acc {acc:.4f}\nmatrice de confusion ({' '.join(CLASSES)}):\n{cm}")
    np.savetxt("confusion_matrix.csv", cm, "%d", ",")
