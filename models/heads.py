import torch
import torch.nn as nn


class LinearProbeHead(nn.Module):
    """Original head from run_linear_head.py and ensemble_test.py."""
    def __init__(self, in_features: int, num_classes: int):
        super().__init__()
        self.fc = nn.Linear(in_features, num_classes)

    def forward(self, x):
        x = x / x.norm(p=2, dim=-1, keepdim=True)
        return self.fc(x)


class TwoLayerMLPHead(nn.Module):
    """Original head from run_mlp_head.py."""
    def __init__(self, in_features: int, num_classes: int, hidden_dim: int = 256, dropout_p: float = 0.4):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_features, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.GELU(),
            nn.Dropout(p=dropout_p),
            nn.Linear(hidden_dim, num_classes)
        )

    def forward(self, x):
        x = x / x.norm(p=2, dim=-1, keepdim=True)
        return self.net(x)


class HabitusFusionHead(nn.Module):
    """Original dorsal projection and multi-view habitus concatenation from legacy T2 and T3."""
    def __init__(self, in_features: int, num_classes: int, dropout_p: float = 0.0):
        super().__init__()
        self.dorsal_head = nn.Sequential(
            nn.Linear(in_features, 256),
            nn.ReLU(),
            nn.Linear(256, 128)
        )
        proj_layers = [
            nn.Linear(256, 128),
            nn.BatchNorm1d(128),
            nn.ReLU()
        ]
        if dropout_p > 0.0:
            proj_layers.append(nn.Dropout(p=dropout_p))
        proj_layers.append(nn.Linear(128, 68))

        self.projection = nn.Sequential(*proj_layers)
        self.classifier = nn.Linear(68, num_classes)

    def forward(self, dorsal_features):
        batch_size = dorsal_features.size(0)
        device = dorsal_features.device

        dorsal_emb = self.dorsal_head(dorsal_features)
        frontal_emb = torch.zeros(batch_size, 64, device=device)
        ventral_emb = torch.zeros(batch_size, 32, device=device)
        lateral_emb = torch.zeros(batch_size, 32, device=device)

        habitus_256 = torch.cat([dorsal_emb, frontal_emb, ventral_emb, lateral_emb], dim=1)
        sample_embedding = self.projection(habitus_256)
        return self.classifier(sample_embedding)