"""CNN de reconnaissance de caractères, entraîné from scratch."""
import numpy as np
import torch
from torch import nn

from .plate import CLASSES, segment, assemble


def block(i, o):
    return nn.Sequential(nn.Conv2d(i, o, 3, padding=1), nn.BatchNorm2d(o),
                         nn.ReLU(), nn.MaxPool2d(2))


class CharCNN(nn.Module):
    def __init__(self, n=len(CLASSES)):
        super().__init__()
        self.net = nn.Sequential(
            block(1, 32), block(32, 64), block(64, 128), nn.Flatten(),
            nn.Linear(128 * 4 * 4, 256), nn.ReLU(), nn.Dropout(0.4), nn.Linear(256, n))

    def forward(self, x):
        return self.net(x)


class PlateReader:
    def __init__(self, weights):
        self.model = CharCNN()
        self.model.load_state_dict(torch.load(weights, map_location="cpu"))
        self.model.eval()

    @torch.no_grad()
    def __call__(self, plate_img):
        chars = segment(plate_img)
        if not chars:
            return None
        x = torch.from_numpy(np.stack(chars)).float().unsqueeze(1) / 255
        return assemble([CLASSES[i] for i in self.model(x).argmax(1).tolist()])
