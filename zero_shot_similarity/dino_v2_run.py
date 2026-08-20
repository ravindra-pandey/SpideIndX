import argparse
from pathlib import Path
from typing import Literal, Optional, Tuple, Union

import numpy as np
import torch
import torchvision.transforms as T
from PIL import Image

DINOModelName = Literal[
    "dinov2_vits14",
    "dinov2_vitb14",
    "dinov2_vitl14",
    "dinov2_vitg14",
    "dinov2_vits14_reg",
    "dinov2_vitb14_reg",
    "dinov2_vitl14_reg",
    "dinov2_vitg14_reg",
]


class DinoV2Runner:
    def __init__(
        self,
        model_name: DINOModelName = "dinov2_vitb14",
        device: Optional[str] = None,
        use_half_precision: bool = True,
    ) -> None:
        """
        Runner for extracting features and dense representations using DINOv2.
        """
        self.device = torch.device(
            device if device is not None else ("cuda" if torch.cuda.is_available() else "cpu")
        )
        self.use_half_precision = use_half_precision and self.device.type == "cuda"
        self.patch_size = 14

        print(f"Loading {model_name} on {self.device}...")
        self.model = torch.hub.load("facebookresearch/dinov2", model_name)
        self.model.to(self.device).eval()

        if self.use_half_precision:
            self.model.half()

        self.transform = T.Compose(
            [
                T.ToTensor(),
                T.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
            ]
        )

    def _prepare_image(
        self,
        image: Union[str, Path, Image.Image],
        target_size: Optional[Tuple[int, int]] = None,
    ) -> Tuple[torch.Tensor, Tuple[int, int]]:
        """
        Loads and transforms image. Ensures dimensions are multiples of patch_size (14).
        """
        if isinstance(image, (str, Path)):
            img = Image.open(image).convert("RGB")
        else:
            img = image.convert("RGB")

        if target_size is not None:
            w, h = target_size
        else:
            w, h = img.size

        # Fit to nearest multiple of patch_size (14)
        new_w = (w // self.patch_size) * self.patch_size
        new_h = (h // self.patch_size) * self.patch_size

        if (new_w, new_h) != (img.width, img.height):
            img = img.resize((new_w, new_h), Image.Resampling.BICUBIC)

        tensor = self.transform(img).unsqueeze(0).to(self.device)
        if self.use_half_precision:
            tensor = tensor.half()

        patch_grid_shape = (new_h // self.patch_size, new_w // self.patch_size)
        return tensor, patch_grid_shape

    @torch.inference_mode()
    def get_cls_token(
        self,
        image: Union[str, Path, Image.Image],
        target_size: Optional[Tuple[int, int]] = (224, 224),
        normalize: bool = True,
    ) -> np.ndarray:
        """
        Extracts global CLS token feature embedding for an image.
        """
        tensor, _ = self._prepare_image(image, target_size=target_size)
        features = self.model(tensor)

        if normalize:
            features = torch.nn.functional.normalize(features, dim=-1)

        return features.squeeze(0).cpu().float().numpy()

    @torch.inference_mode()
    def get_intermediate_features(
        self,
        image: Union[str, Path, Image.Image],
        target_size: Optional[Tuple[int, int]] = (518, 518),
        n_layers: int = 1,
        return_patch_tokens: bool = True,
        return_cls_token: bool = False,
        reshape_spatial: bool = True,
    ) -> dict:
        """
        Extracts token representations across intermediate transformer blocks.
        """
        tensor, (patch_h, patch_w) = self._prepare_image(image, target_size=target_size)
        
        # Returns tuple of outputs from the last `n_layers` blocks
        blocks_out = self.model.get_intermediate_layers(
            tensor,
            n=n_layers,
            return_class_token=return_cls_token,
            reshape=False,
        )

        results = {}
        if return_cls_token:
            patch_tokens, cls_tokens = zip(*blocks_out)
            results["cls_tokens"] = [c.squeeze(0).cpu().float().numpy() for c in cls_tokens]
        else:
            patch_tokens = blocks_out

        processed_patches = []
        for p in patch_tokens:
            p_cpu = p.squeeze(0).cpu().float()
            if reshape_spatial:
                # Shape: (H_patches, W_patches, Embed_Dim)
                p_cpu = p_cpu.reshape(patch_h, patch_w, -1)
            processed_patches.append(p_cpu.numpy())

        results["patch_tokens"] = processed_patches
        results["spatial_shape"] = (patch_h, patch_w)
        return results


def parse_args():
    parser = argparse.ArgumentParser(description="DINOv2 Feature Extractor Runner")
    parser.add_argument("--image_path", type=str, required=True, help="Path to input image")
    parser.add_argument(
        "--model",
        type=str,
        default="dinov2_vitb14",
        choices=[
            "dinov2_vits14", "dinov2_vitb14", "dinov2_vitl14", "dinov2_vitg14",
            "dinov2_vits14_reg", "dinov2_vitb14_reg", "dinov2_vitl14_reg", "dinov2_vitg14_reg"
        ],
        help="DINOv2 backbone model variant",
    )
    parser.add_argument("--device", type=str, default=None, help="Inference device (cuda/cpu)")
    parser.add_argument("--extract_dense", action="store_true", help="Extract spatial patch tokens")
    parser.add_argument("--img_size", type=int, default=518, help="Resize image dimension (multiple of 14)")
    return parser.parse_args()


def main():
    args = parse_args()
    runner = DinoV2Runner(model_name=args.model, device=args.device)

    if args.extract_dense:
        dense_out = runner.get_intermediate_features(
            image=args.image_path,
            target_size=(args.img_size, args.img_size),
            n_layers=1,
            return_cls_token=True,
        )
        patch_feats = dense_out["patch_tokens"][0]
        print(f"Spatial Grid: {dense_out['spatial_shape']}")
        print(f"Dense Feature Map Shape: {patch_feats.shape}")
    else:
        cls_feat = runner.get_cls_token(
            image=args.image_path,
            target_size=(224, 224),
        )
        print(f"CLS Embedding Shape: {cls_feat.shape}")


if __name__ == "__main__":
    main()