import torch
import torch.nn as nn
from torchvision import models, transforms
from torchvision.models import ConvNeXt_Base_Weights, RegNet_Y_16GF_Weights, Swin_V2_B_Weights
import open_clip
from utils.dataset import ResizeWithPadding


def get_backbone(model_name: str, input_size: int = 518, device: str = "cuda"):
    model_name = model_name.lower()

    if model_name == "dinov2":
        backbone = torch.hub.load("facebookresearch/dinov2", "dinov2_vitl14").to(device)
        backbone.eval()
        feature_dim = 1024
        eval_transform = transforms.Compose([
            ResizeWithPadding(size=input_size, fill=(255, 255, 255)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])

        def extract_fn(imgs):
            feats = backbone(imgs)
            return feats[0] if isinstance(feats, tuple) else feats

    elif model_name == "openclip":
        model, _, eval_transform = open_clip.create_model_and_transforms(
            "ViT-H-14", pretrained="laion2b_s32b_b79k", device=device
        )
        model.eval()
        feature_dim = 1024

        def extract_fn(imgs):
            return model.encode_image(imgs)

    elif model_name == "convnext":
        weights = ConvNeXt_Base_Weights.DEFAULT
        eval_transform = weights.transforms()
        backbone = models.convnext_base(weights=weights).to(device)
        backbone.classifier[2] = nn.Identity()
        backbone.eval()
        feature_dim = 1024

        def extract_fn(imgs):
            return backbone(imgs)

    elif model_name == "convnextv2":
        try:
            import timm
        except ImportError as exc:
            raise ImportError(
                "ConvNeXt V2 Huge is loaded with timm. Install it with: pip install timm"
            ) from exc
        # FCMAE, then ImageNet-22k, then ImageNet-1k at 512. The 2816-d pooled vector
        # is the same representation as the torchvision Huge checkpoint Colab does not ship.
        backbone = timm.create_model(
            "convnextv2_huge.fcmae_ft_in22k_in1k_512",
            pretrained=True,
            num_classes=0,
        ).to(device)
        backbone.eval()
        feature_dim = backbone.num_features
        data_config = timm.data.resolve_data_config({}, model=backbone)
        eval_transform = timm.data.create_transform(**data_config, is_training=False)

        def extract_fn(imgs):
            return backbone(imgs)

    elif model_name == "swin":
        weights = Swin_V2_B_Weights.DEFAULT
        eval_transform = weights.transforms()
        backbone = models.swin_v2_b(weights=weights).to(device)
        backbone.head = nn.Identity()
        backbone.eval()
        feature_dim = 1024

        def extract_fn(imgs):
            return backbone(imgs)

    elif model_name == "regnet":
        weights = RegNet_Y_16GF_Weights.DEFAULT
        eval_transform = weights.transforms()
        backbone = models.regnet_y_16gf(weights=weights).to(device)
        backbone.fc = nn.Identity()
        backbone.eval()
        feature_dim = 3024

        def extract_fn(imgs):
            return backbone(imgs)

    else:
        raise ValueError(f"Unknown model name: {model_name}")

    return extract_fn, eval_transform, feature_dim