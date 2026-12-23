import timm
import torch
from torch import nn


class SolderSiameseNet(nn.Module):
    def __init__(self, c):
        super().__init__()
        n = c["embedding_dim"]
        self.encoder = timm.create_model(
            c["backbone"], pretrained=c["pretrained"], num_classes=0
        )
        self.embedding = nn.Sequential(
            nn.Linear(self.encoder.num_features, 256),
            nn.LayerNorm(256),
            nn.GELU(),
            nn.Linear(256, n),
        )
        self.quality = nn.Sequential(nn.Linear(n, 64), nn.GELU(), nn.Linear(64, 1))
        self.pair = nn.Sequential(
            nn.Linear(2 * n, 128),
            nn.GELU(),
            nn.Dropout(c["dropout"]),
            nn.Linear(128, 1),
        )

    def forward(self, left, right):
        a, b = self.embedding(self.encoder(torch.cat([left, right]))).chunk(2)
        p = self.pair(torch.cat([(a - b).abs(), a * b], 1))
        return dict(
            left_logits=self.quality(a),
            right_logits=self.quality(b),
            pair_logits=p,
            left_embedding=a,
            right_embedding=b,
        )


def logits(out):
    return torch.cat([out[k + "_logits"] for k in ("left", "right", "pair")], 1)


def objective(out, y, c, extra_loss=None):
    x = logits(out).float()
    losses = nn.functional.binary_cross_entropy_with_logits(
        x, y, pos_weight=x.new_tensor(c["pos_weight"]), reduction="none"
    ).mean(0)
    total = c["lambda_quality"] * losses[:2].mean() + c["lambda_pair"] * losses[2]
    return total if extra_loss is None else total + extra_loss(out, y)
