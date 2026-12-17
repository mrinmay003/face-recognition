"""
Face-embedding network + ArcFace loss head.

Backbone : ResNet-50 (ImageNet pre-trained) on 112x112 aligned faces
Head     : BN -> Dropout -> FC(2048*4*4 -> 512) -> BN   (the "E" output block
           from the ArcFace paper); the 512-d vector is the face embedding.
Loss     : ArcFace (additive angular margin, s=64, m=0.5). At test time the
           classifier is thrown away and faces are compared by the cosine
           similarity of their embeddings, so new people can be enrolled
           without retraining.

The network takes BGR images with raw 0..255 pixel values (exactly what
OpenCV gives you) and does the BGR->RGB swap and ImageNet normalisation
internally, so the exported ONNX model needs no extra preprocessing code.
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
EMBEDDING_SIZE = 512


class InputNorm(nn.Module):
    """BGR 0..255 -> RGB ImageNet-normalised, written as a fixed 1x1 conv
    so it exports to ONNX as a single Conv node."""

    def __init__(self):
        super().__init__()
        w = torch.zeros(3, 3, 1, 1)
        b = torch.zeros(3)
        for out_c, in_c in ((0, 2), (1, 1), (2, 0)):
            w[out_c, in_c, 0, 0] = 1.0 / (255.0 * IMAGENET_STD[out_c])
            b[out_c] = -IMAGENET_MEAN[out_c] / IMAGENET_STD[out_c]
        self.register_buffer("weight", w)
        self.register_buffer("bias", b)

    def forward(self, x):
        return F.conv2d(x, self.weight.to(x.dtype), self.bias.to(x.dtype))


class FaceEmbeddingNet(nn.Module):
    def __init__(self, embedding_size: int = EMBEDDING_SIZE, pretrained: bool = True, dropout: float = 0.4):
        super().__init__()
        weights = torchvision.models.ResNet50_Weights.IMAGENET1K_V2 if pretrained else None
        r = torchvision.models.resnet50(weights=weights)
        self.norm = InputNorm()
        self.body = nn.Sequential(r.conv1, r.bn1, r.relu, r.maxpool,
                                  r.layer1, r.layer2, r.layer3, r.layer4)   # -> 2048 x 4 x 4
        self.head = nn.Sequential(
            nn.BatchNorm2d(2048),
            nn.Dropout(dropout),
            nn.Flatten(),
            nn.Linear(2048 * 4 * 4, embedding_size),
            nn.BatchNorm1d(embedding_size),
        )

    def forward(self, x):
        return self.head(self.body(self.norm(x)))


class ArcFaceHead(nn.Module):
    """Additive angular margin softmax (Deng et al., CVPR 2019)."""

    def __init__(self, embedding_size: int, num_classes: int, s: float = 64.0, m: float = 0.5):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(num_classes, embedding_size))
        nn.init.normal_(self.weight, std=0.01)
        self.s = s
        self.m = m

    def forward(self, emb, labels, m: float | None = None):
        m = self.m if m is None else m
        cos = F.linear(F.normalize(emb.float()), F.normalize(self.weight.float()))
        cos = cos.clamp(-1.0 + 1e-7, 1.0 - 1e-7)
        target = cos.gather(1, labels.view(-1, 1))
        sin = torch.sqrt(1.0 - target * target)
        phi = target * math.cos(m) - sin * math.sin(m)            # cos(theta + m)
        th = math.cos(math.pi - m)
        mm = math.sin(math.pi - m) * m
        phi = torch.where(target > th, phi, target - mm)          # keep it monotonic
        logits = cos.scatter(1, labels.view(-1, 1), phi)
        return logits * self.s, cos
