import torch
import torch.nn as nn
import torch.nn.functional as F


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
class CosinePrototypeHead(nn.Module):
    """
    Learnable metric-learning head. 
    Classifies by measuring cosine distance to learnable class centroids.
    """
    def __init__(self, in_features: int, num_classes: int, scale: float = 15.0):
        super().__init__()
        # Initialize prototypes (centroids) for each class
        self.prototypes = nn.Parameter(torch.randn(num_classes, in_features))
        nn.init.xavier_uniform_(self.prototypes)
        # Temperature/scale factor to spread the softmax distribution
        self.scale = scale

    def forward(self, x):
        # L2 normalize both the input features and the learned prototypes
        x_norm = F.normalize(x, p=2, dim=-1)
        p_norm = F.normalize(self.prototypes, p=2, dim=-1)
        
        # Cosine similarity matrix [-1, 1] scaled up for cross-entropy
        return torch.matmul(x_norm, p_norm.T) * self.scale
    
class MultiDropoutProbe(nn.Module):
    """
    Robust linear probe that averages predictions across multiple dropout masks
    to prevent co-adaptation to small training sets.
    """
    def __init__(self, in_features: int, num_classes: int, num_samples: int = 5, drop_p: float = 0.5):
        super().__init__()
        self.fc = nn.Linear(in_features, num_classes)
        self.num_samples = num_samples
        self.dropout = nn.Dropout(p=drop_p)

    def forward(self, x):
        # Always normalize backbone features first
        x_norm = F.normalize(x, p=2, dim=-1)
        
        if self.training:
            # Generate N different dropout masks for the same batch
            logits = torch.stack([
                self.fc(self.dropout(x_norm)) for _ in range(self.num_samples)
            ])
            # Average the logits across the sample dimension
            return torch.mean(logits, dim=0)
        else:
            # Standard inference (dropout disabled)
            return self.fc(x_norm)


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

# class HabitusFusionMLPHead(nn.Module):
#     """
#     Manual Habitus Multi-View Fusion MLP Head:
#     Dorsal Features -> [256 -> 128] + Concat [Frontal(64), Ventral(32), Lateral(32)] 
#     -> Habitus(256) -> [128 -> BN -> ReLU -> Dropout(0.3) -> 68] -> Classifier(num_classes)
#     """
#     def __init__(self, in_features: int, num_classes: int, dropout_p: float = 0.3):
#         super().__init__()
#         # 1. Project input backbone features down to dorsal embedding
#         self.dorsal_head = nn.Sequential(
#             nn.Linear(in_features, 256),
#             nn.ReLU(),
#             nn.Linear(256, 128)
#         )
#         # 2. Multi-view fusion projection
#         self.projection = nn.Sequential(
#             nn.Linear(256, 128),
#             nn.BatchNorm1d(128),
#             nn.ReLU(),
#             nn.Dropout(p=dropout_p),
#             nn.Linear(128, 68)
#         )
#         # 3. Final classification head
#         self.classifier = nn.Linear(68, num_classes)

#     def forward(self, dorsal_features):
#         batch_size = dorsal_features.size(0)
#         device = dorsal_features.device

#         # L2-normalize backbone features
#         dorsal_norm = dorsal_features / dorsal_features.norm(p=2, dim=-1, keepdim=True)
#         dorsal_emb = self.dorsal_head(dorsal_norm)

#         # Multi-view zero-placeholders
#         frontal_emb = torch.zeros(batch_size, 64, device=device)
#         ventral_emb = torch.zeros(batch_size, 32, device=device)
#         lateral_emb = torch.zeros(batch_size, 32, device=device)

#         # Concatenate into 256-D habitus vector
#         habitus_256 = torch.cat([dorsal_emb, frontal_emb, ventral_emb, lateral_emb], dim=1)
#         sample_embedding = self.projection(habitus_256)
#         return self.classifier(sample_embedding)
