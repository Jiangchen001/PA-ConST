"""GPU-accelerated (FP16) spot-level patch embedding extraction for H&E images.

Supports 4 open-access foundation model tiers on an 8 GB GPU (e.g. RTX 4070):
  - Level 0: ``resnet50`` (ImageNet CNN), ``dinov2_base`` (general vision ViT-B)
  - Level 1: ``phikon`` (Owkin ViT-B trained on 40M TCGA pathology tiles, open weights)
  - Level 2: ``phikon_v2`` (Owkin DINOv2-L trained on 460M pathology tiles, open weights)
  - Optional (requires HF token): ``uni`` (MahmoodLab/UNI), ``conch`` (MahmoodLab/CONCH)
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Callable

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

Image.MAX_IMAGE_PIXELS = None

SUPPORTED_ENCODERS = {
    "resnet50": {"tier": 0, "dim": 2048, "type": "timm", "repo": "resnet50"},
    "dinov2_base": {"tier": 0, "dim": 768, "type": "hf_vit", "repo": "facebook/dinov2-base"},
    "phikon": {"tier": 1, "dim": 768, "type": "hf_vit", "repo": "owkin/phikon"},
    "phikon_v2": {"tier": 2, "dim": 1024, "type": "hf_vit", "repo": "owkin/phikon-v2"},
    "uni": {"tier": 3, "dim": 1024, "type": "timm_uni", "repo": "hf-hub:MahmoodLab/UNI"},
}


class SpotPatchDataset(Dataset):
    """Extracts square H&E patches centered at spot pixel coordinates (x, y)."""

    def __init__(
        self,
        image_path: str | Path,
        pixel_coords: np.ndarray,
        patch_size: int = 224,
        transform: Callable | None = None,
    ) -> None:
        self.img = Image.open(image_path).convert("RGB")
        self.w, self.h = self.img.size
        self.coords = np.asarray(pixel_coords, dtype=np.float32)
        self.patch_size = int(patch_size)
        self.half = self.patch_size // 2
        self.transform = transform

    def __len__(self) -> int:
        return len(self.coords)

    def __getitem__(self, idx: int) -> torch.Tensor:
        cx, cy = self.coords[idx]
        x0 = int(round(cx)) - self.half
        y0 = int(round(cy)) - self.half
        x1 = x0 + self.patch_size
        y1 = y0 + self.patch_size

        # Pad with white (typical H&E slide background) if patch crosses border
        if x0 < 0 or y0 < 0 or x1 > self.w or y1 > self.h:
            patch = Image.new("RGB", (self.patch_size, self.patch_size), (245, 245, 245))
            src_x0, src_y0 = max(0, x0), max(0, y0)
            src_x1, src_y1 = min(self.w, x1), min(self.h, y1)
            if src_x1 > src_x0 and src_y1 > src_y0:
                crop = self.img.crop((src_x0, src_y0, src_x1, src_y1))
                patch.paste(crop, (src_x0 - x0, src_y0 - y0))
        else:
            patch = self.img.crop((x0, y0, x1, y1))

        if self.transform is not None:
            return self.transform(patch)
        return transforms.ToTensor()(patch)


def load_encoder(
    encoder_name: str,
    device: str | torch.device = "cuda",
) -> tuple[torch.nn.Module, Callable, int]:
    """Load frozen encoder, standard image transform, and output embedding dim."""
    if encoder_name not in SUPPORTED_ENCODERS:
        raise ValueError(f"Unsupported encoder {encoder_name}. Choose from {list(SUPPORTED_ENCODERS)}")

    spec = SUPPORTED_ENCODERS[encoder_name]
    device = torch.device(device if torch.cuda.is_available() else "cpu")

    if spec["type"] == "timm":
        import timm

        model = timm.create_model(spec["repo"], pretrained=True, num_classes=0)
        cfg = timm.data.resolve_model_data_config(model)
        tf = timm.data.create_transform(**cfg, is_training=False)
        model.eval().to(device)
        return model, tf, spec["dim"]

    if spec["type"] == "hf_vit":
        from transformers import AutoImageProcessor, AutoModel

        repo = spec["repo"]
        processor = AutoImageProcessor.from_pretrained(repo)
        model = AutoModel.from_pretrained(repo)
        mean = getattr(processor, "image_mean", [0.485, 0.456, 0.406])
        std = getattr(processor, "image_std", [0.229, 0.224, 0.225])
        size = 224
        if hasattr(processor, "crop_size") and isinstance(processor.crop_size, dict):
            size = processor.crop_size.get("height", 224)
        elif hasattr(processor, "size") and isinstance(processor.size, dict):
            size = processor.size.get("shortest_edge", processor.size.get("height", 224))

        tf = transforms.Compose(
            [
                transforms.Resize((size, size), interpolation=transforms.InterpolationMode.BICUBIC),
                transforms.ToTensor(),
                transforms.Normalize(mean=mean, std=std),
            ]
        )

        class _HFWrapper(torch.nn.Module):
            def __init__(self, backbone: torch.nn.Module):
                super().__init__()
                self.backbone = backbone

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                out = self.backbone(pixel_values=x)
                return out.last_hidden_state[:, 0, :]

        wrapped = _HFWrapper(model).eval().to(device)
        return wrapped, tf, spec["dim"]

    if spec["type"] == "timm_uni":
        import timm

        model = timm.create_model(
            spec["repo"],
            pretrained=True,
            init_values=1e-5,
            dynamic_img_size=True,
        )
        tf = transforms.Compose(
            [
                transforms.Resize((224, 224), interpolation=transforms.InterpolationMode.BICUBIC),
                transforms.ToTensor(),
                transforms.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
            ]
        )
        model.eval().to(device)
        return model, tf, spec["dim"]

    raise RuntimeError(f"Unhandled encoder spec: {spec}")


@torch.no_grad()
def extract_slide_embeddings(
    image_path: str | Path,
    pixel_coords: np.ndarray,
    encoder_name: str,
    patch_size: int = 224,
    batch_size: int = 64,
    device: str = "cuda",
    model_bundle: tuple[torch.nn.Module, Callable, int] | None = None,
) -> np.ndarray:
    """Extract spot embeddings of shape ``(n_spots, dim)`` in float32 using FP16 autocast."""
    dev = torch.device(device if torch.cuda.is_available() else "cpu")
    if model_bundle is None:
        model, tf, _ = load_encoder(encoder_name, device=dev)
    else:
        model, tf, _ = model_bundle

    ds = SpotPatchDataset(image_path, pixel_coords, patch_size=patch_size, transform=tf)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=0, pin_memory=(dev.type == "cuda"))

    chunks: list[np.ndarray] = []
    use_amp = dev.type == "cuda"
    for batch in loader:
        batch = batch.to(dev, non_blocking=True)
        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
            feats = model(batch)
        chunks.append(feats.float().cpu().numpy())

    return np.concatenate(chunks, axis=0).astype(np.float32)
