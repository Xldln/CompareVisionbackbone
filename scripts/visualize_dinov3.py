#!/usr/bin/env python3

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image
from sklearn.decomposition import PCA


PATCH_SIZE = 16
SAT493M_MEAN = np.array([0.430, 0.411, 0.296], dtype=np.float32)
SAT493M_STD = np.array([0.213, 0.156, 0.143], dtype=np.float32)
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp", ".webp"}


@dataclass
class ImageFeatures:
    image_path: Path
    sample_name: str
    scale: int
    display_image: np.ndarray
    patch_tokens: np.ndarray
    cls_token: np.ndarray
    grid_size: tuple[int, int]
    resized_size: tuple[int, int]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Visualize DINOv3 remote-sensing features with PCA pseudo-color maps, "
            "patch similarity heatmaps, and image retrieval."
        )
    )
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=None,
        help="Input image directory. Alias for --input when you want to run a whole folder.",
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("assets"),
        help="Input image path or directory. Defaults to assets/.",
    )
    parser.add_argument(
        "--weights",
        type=Path,
        default=Path("weights/dinov3/dinov3_vitl16_pretrain_sat493m-eadcf0ff.pth"),
        help="Path to the local DINOv3 checkpoint.",
    )
    parser.add_argument(
        "--repo-dir",
        type=Path,
        default=Path("thirdparty/dinov3"),
        help=(
            "Optional local clone of facebookresearch/dinov3. "
            "If missing, torch.hub will fetch the repo from GitHub."
        ),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs/dinov3_viz"),
        help="Where visualizations and retrieval summaries are written.",
    )
    parser.add_argument(
        "--device",
        default="auto",
        choices=["auto", "cpu", "cuda"],
        help="Inference device.",
    )
    parser.add_argument(
        "--scales",
        default="512,1024",
        help=(
            "Comma-separated fixed square input sizes, for example: 512,1024,1536. "
            "Each scale generates a separate overview and retrieval set."
        ),
    )
    parser.add_argument(
        "--max-edge",
        type=int,
        default=None,
        help="Legacy single-scale alias. If set, overrides --scales with one fixed input size.",
    )
    parser.add_argument(
        "--topk",
        type=int,
        default=3,
        help="How many nearest-neighbor retrieval matches to render per image.",
    )
    parser.add_argument(
        "--query-points",
        default="0.5,0.5;0.33,0.33;0.67,0.67",
        help=(
            "Semicolon-separated normalized patch query coordinates for similarity maps, "
            "for example: 0.5,0.5;0.2,0.8"
        ),
    )
    parser.add_argument(
        "--crop",
        default=None,
        help=(
            "Optional crop box on the original image before resizing, formatted as x1,y1,x2,y2. "
            "Useful for zooming into small targets."
        ),
    )
    return parser.parse_args()


def resolve_device(requested: str) -> torch.device:
    if requested == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested but is not available.")
        return torch.device("cuda")
    if requested == "cpu":
        return torch.device("cpu")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def parse_query_points(raw_points: str) -> list[tuple[float, float]]:
    points: list[tuple[float, float]] = []
    for chunk in raw_points.split(";"):
        chunk = chunk.strip()
        if not chunk:
            continue
        x_str, y_str = chunk.split(",")
        x = float(x_str)
        y = float(y_str)
        if not (0.0 <= x <= 1.0 and 0.0 <= y <= 1.0):
            raise ValueError(f"Query point {chunk!r} must be in [0, 1].")
        points.append((x, y))
    if not points:
        raise ValueError("At least one query point is required.")
    return points


def parse_scales(raw_scales: str, max_edge: int | None) -> list[int]:
    if max_edge is not None:
        return [max_edge]

    scales: list[int] = []
    for chunk in raw_scales.split(","):
        chunk = chunk.strip()
        if not chunk:
            continue
        scale = int(chunk)
        if scale < PATCH_SIZE:
            raise ValueError(f"Scale must be >= {PATCH_SIZE}, got {scale}.")
        scale = max(PATCH_SIZE, (scale // PATCH_SIZE) * PATCH_SIZE)
        if scale not in scales:
            scales.append(scale)
    if not scales:
        raise ValueError("At least one inference scale is required.")
    return scales


def parse_crop(raw_crop: str | None) -> tuple[int, int, int, int] | None:
    if raw_crop is None:
        return None
    parts = [int(part.strip()) for part in raw_crop.split(",")]
    if len(parts) != 4:
        raise ValueError("Crop must be x1,y1,x2,y2.")
    x1, y1, x2, y2 = parts
    if x2 <= x1 or y2 <= y1:
        raise ValueError("Crop must satisfy x2>x1 and y2>y1.")
    return x1, y1, x2, y2


def list_images(input_path: Path) -> list[Path]:
    if input_path.is_file():
        return [input_path]
    if not input_path.exists():
        raise FileNotFoundError(f"Input path does not exist: {input_path}")
    image_paths = sorted(
        path for path in input_path.rglob("*") if path.suffix.lower() in IMAGE_EXTENSIONS
    )
    if not image_paths:
        raise FileNotFoundError(f"No images found under {input_path}")
    return image_paths


def resolve_square_size(size: int) -> int:
    if size < PATCH_SIZE:
        raise ValueError(f"Input size must be >= {PATCH_SIZE}, got {size}.")
    return max(PATCH_SIZE, (size // PATCH_SIZE) * PATCH_SIZE)


def preprocess_image(
    image_path: Path,
    input_size: int,
    crop_box: tuple[int, int, int, int] | None,
) -> tuple[torch.Tensor, np.ndarray, tuple[int, int], str]:
    with Image.open(image_path) as image:
        image = image.convert("RGB")
        sample_name = image_path.stem
        if crop_box is not None:
            x1, y1, x2, y2 = crop_box
            width0, height0 = image.size
            x1 = min(max(0, x1), width0 - 1)
            y1 = min(max(0, y1), height0 - 1)
            x2 = min(max(x1 + 1, x2), width0)
            y2 = min(max(y1 + 1, y2), height0)
            image = image.crop((x1, y1, x2, y2))
            sample_name = f"{sample_name}_crop_{x1}_{y1}_{x2}_{y2}"
        fixed_size = resolve_square_size(input_size)
        resized = image.resize((fixed_size, fixed_size), Image.BICUBIC)

    image_array = np.asarray(resized, dtype=np.float32) / 255.0
    normalized = (image_array - SAT493M_MEAN) / SAT493M_STD
    tensor = torch.from_numpy(normalized.transpose(2, 0, 1)).unsqueeze(0)
    return tensor, image_array, (fixed_size // PATCH_SIZE, fixed_size // PATCH_SIZE), sample_name


def load_model(weights_path: Path, repo_dir: Path, device: torch.device) -> torch.nn.Module:
    if not weights_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {weights_path}")

    hub_source = str(repo_dir) if repo_dir.exists() else "facebookresearch/dinov3"
    hub_kwargs = {"source": "local"} if repo_dir.exists() else {}

    model = torch.hub.load(
        hub_source,
        "dinov3_vitl16",
        weights=str(weights_path.resolve()),
        **hub_kwargs,
    )
    model.eval()
    model.to(device)
    return model


def split_tokens(tokens: torch.Tensor, grid_size: tuple[int, int]) -> tuple[torch.Tensor, torch.Tensor]:
    if tokens.ndim != 3 or tokens.shape[0] != 1:
        raise ValueError(f"Unexpected token shape: {tuple(tokens.shape)}")

    h_tokens, w_tokens = grid_size
    patch_count = h_tokens * w_tokens
    total_tokens = tokens.shape[1]

    if total_tokens == patch_count:
        return tokens.mean(dim=1), tokens[0]
    if total_tokens < patch_count + 1:
        raise ValueError(
            f"Token count {total_tokens} is smaller than expected patch count {patch_count}."
        )

    non_patch_tokens = total_tokens - patch_count
    cls_token = tokens[:, 0]
    patch_tokens = tokens[0, non_patch_tokens:, :]
    return cls_token, patch_tokens


def extract_tokens(model: torch.nn.Module, pixel_values: torch.Tensor, grid_size: tuple[int, int]) -> tuple[np.ndarray, np.ndarray]:
    with torch.inference_mode():
        if hasattr(model, "forward_features"):
            outputs = model.forward_features(pixel_values)
        else:
            outputs = model(pixel_values)

    cls_token: torch.Tensor | None = None
    patch_tokens: torch.Tensor | None = None

    if isinstance(outputs, dict):
        if "x_norm_patchtokens" in outputs:
            patch_tokens = outputs["x_norm_patchtokens"][0]
        elif "patch_tokens" in outputs:
            patch_tokens = outputs["patch_tokens"][0]

        if "x_norm_clstoken" in outputs:
            cls_token = outputs["x_norm_clstoken"][0]
        elif "cls_token" in outputs:
            cls_token = outputs["cls_token"][0]

        if patch_tokens is None and "x_prenorm" in outputs:
            cls_tensor, patch_tensor = split_tokens(outputs["x_prenorm"], grid_size)
            cls_token = cls_tensor[0]
            patch_tokens = patch_tensor
    elif torch.is_tensor(outputs):
        cls_tensor, patch_tensor = split_tokens(outputs, grid_size)
        cls_token = cls_tensor[0]
        patch_tokens = patch_tensor
    elif isinstance(outputs, (list, tuple)) and outputs and torch.is_tensor(outputs[0]):
        cls_tensor, patch_tensor = split_tokens(outputs[0], grid_size)
        cls_token = cls_tensor[0]
        patch_tokens = patch_tensor

    if patch_tokens is None:
        raise RuntimeError(
            "Could not recover patch tokens from the model output. "
            "If the upstream DINOv3 API changed, inspect model.forward_features(...) and adapt parsing."
        )

    if cls_token is None:
        cls_token = patch_tokens.mean(dim=0)

    return (
        patch_tokens.detach().cpu().numpy().astype(np.float32),
        cls_token.detach().cpu().numpy().astype(np.float32),
    )


def robust_minmax(array: np.ndarray) -> np.ndarray:
    lo = np.percentile(array, 2, axis=(0, 1), keepdims=True)
    hi = np.percentile(array, 98, axis=(0, 1), keepdims=True)
    scaled = (array - lo) / np.maximum(hi - lo, 1e-6)
    return np.clip(scaled, 0.0, 1.0)


def make_pca_rgb(patch_tokens: np.ndarray, grid_size: tuple[int, int]) -> np.ndarray:
    components = PCA(n_components=3).fit_transform(patch_tokens)
    h_tokens, w_tokens = grid_size
    rgb = components.reshape(h_tokens, w_tokens, 3)
    return robust_minmax(rgb)


def cosine_similarity_map(patch_tokens: np.ndarray, query_index: int, grid_size: tuple[int, int]) -> np.ndarray:
    normalized = patch_tokens / np.linalg.norm(patch_tokens, axis=1, keepdims=True).clip(min=1e-8)
    query = normalized[query_index]
    similarity = normalized @ query
    h_tokens, w_tokens = grid_size
    return similarity.reshape(h_tokens, w_tokens)


def query_index_from_point(point: tuple[float, float], grid_size: tuple[int, int]) -> tuple[int, int, int]:
    h_tokens, w_tokens = grid_size
    col = min(w_tokens - 1, max(0, int(round(point[0] * (w_tokens - 1)))))
    row = min(h_tokens - 1, max(0, int(round(point[1] * (h_tokens - 1)))))
    return row * w_tokens + col, row, col


def upsample_patch_map(patch_map: np.ndarray, resized_size: tuple[int, int]) -> np.ndarray:
    height, width = resized_size
    if patch_map.ndim == 2:
        patch_image = Image.fromarray(patch_map.astype(np.float32), mode="F")
        resized = patch_image.resize((width, height), Image.BICUBIC)
        return np.asarray(resized, dtype=np.float32)

    if patch_map.ndim == 3 and patch_map.shape[2] == 3:
        patch_image = Image.fromarray((patch_map * 255.0).clip(0, 255).astype(np.uint8), mode="RGB")
        resized = patch_image.resize((width, height), Image.BICUBIC)
        return np.asarray(resized, dtype=np.float32) / 255.0

    raise ValueError(f"Unsupported patch map shape: {patch_map.shape}")


def render_overview(
    features: ImageFeatures,
    output_path: Path,
    query_points: list[tuple[float, float]],
) -> None:
    pca_rgb = make_pca_rgb(features.patch_tokens, features.grid_size)
    pca_rgb = upsample_patch_map(pca_rgb, features.resized_size)

    panel_count = 2 + len(query_points)
    fig, axes = plt.subplots(1, panel_count, figsize=(4 * panel_count, 4))
    axes = np.atleast_1d(axes)

    axes[0].imshow(features.display_image)
    axes[0].set_title("Input")
    axes[0].axis("off")

    axes[1].imshow(pca_rgb)
    axes[1].set_title("Patch PCA RGB")
    axes[1].axis("off")

    for idx, point in enumerate(query_points, start=2):
        query_index, row, col = query_index_from_point(point, features.grid_size)
        similarity = cosine_similarity_map(features.patch_tokens, query_index, features.grid_size)
        similarity = upsample_patch_map(similarity, features.resized_size)

        axes[idx].imshow(features.display_image)
        heatmap = axes[idx].imshow(similarity, cmap="turbo", alpha=0.55, vmin=-1.0, vmax=1.0)
        patch_center_x = (col + 0.5) * PATCH_SIZE
        patch_center_y = (row + 0.5) * PATCH_SIZE
        axes[idx].scatter([patch_center_x], [patch_center_y], c="red", s=30, marker="x")
        axes[idx].set_title(f"Similarity q=({point[0]:.2f}, {point[1]:.2f})")
        axes[idx].axis("off")
        fig.colorbar(heatmap, ax=axes[idx], fraction=0.046, pad=0.04)

    fig.suptitle(f"{features.image_path.name} | scale={features.scale}")
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def render_retrieval(
    query_image: np.ndarray,
    gallery: list[ImageFeatures],
    similarities: np.ndarray,
    query_index: int,
    topk: int,
    output_path: Path,
) -> None:
    ranking = np.argsort(-similarities)
    ranking = [idx for idx in ranking if idx != query_index][:topk]

    panel_count = 1 + len(ranking)
    fig, axes = plt.subplots(1, panel_count, figsize=(4 * panel_count, 4))
    axes = np.atleast_1d(axes)

    axes[0].imshow(query_image)
    axes[0].set_title("Query")
    axes[0].axis("off")

    for plot_idx, match_idx in enumerate(ranking, start=1):
        axes[plot_idx].imshow(gallery[match_idx].display_image)
        score = similarities[match_idx]
        axes[plot_idx].set_title(
            f"Top {plot_idx}\n{gallery[match_idx].image_path.name}\nscale={gallery[match_idx].scale} cos={score:.3f}"
        )
        axes[plot_idx].axis("off")

    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def normalize_rows(matrix: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(matrix, axis=1, keepdims=True).clip(min=1e-8)
    return matrix / norms


def main() -> None:
    args = parse_args()
    if args.input_dir is not None:
        args.input = args.input_dir
    device = resolve_device(args.device)
    query_points = parse_query_points(args.query_points)
    scales = parse_scales(args.scales, args.max_edge)
    crop_box = parse_crop(args.crop)
    image_paths = list_images(args.input)

    print(f"[info] device={device}")
    print(f"[info] images={len(image_paths)} from {args.input}")
    print(f"[info] loading model with weights: {args.weights}")
    model = load_model(args.weights, args.repo_dir, device)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    for scale in scales:
        print(f"[info] scale={scale}")
        all_features: list[ImageFeatures] = []
        for image_path in image_paths:
            print(f"[info] extracting features: {image_path} @ scale={scale}")
            pixel_values, display_image, grid_size, sample_name = preprocess_image(image_path, scale, crop_box)
            pixel_values = pixel_values.to(device)
            patch_tokens, cls_token = extract_tokens(model, pixel_values, grid_size)
            all_features.append(
                ImageFeatures(
                    image_path=image_path,
                    sample_name=sample_name,
                    scale=scale,
                    display_image=display_image,
                    patch_tokens=patch_tokens,
                    cls_token=cls_token,
                    grid_size=grid_size,
                    resized_size=display_image.shape[:2],
                )
            )

        overview_dir = args.output_dir / f"overview_scale_{scale}"
        retrieval_dir = args.output_dir / f"retrieval_scale_{scale}"
        for features in all_features:
            render_overview(
                features=features,
                output_path=overview_dir / f"{features.sample_name}_overview.png",
                query_points=query_points,
            )

        global_features = normalize_rows(np.stack([item.cls_token for item in all_features], axis=0))
        similarity_matrix = global_features @ global_features.T
        for index, features in enumerate(all_features):
            render_retrieval(
                query_image=features.display_image,
                gallery=all_features,
                similarities=similarity_matrix[index],
                query_index=index,
                topk=min(args.topk, max(0, len(all_features) - 1)),
                output_path=retrieval_dir / f"{features.sample_name}_retrieval.png",
            )

        np.save(args.output_dir / f"retrieval_similarity_scale_{scale}.npy", similarity_matrix)
    print(f"[done] wrote visualizations to {args.output_dir}")


if __name__ == "__main__":
    main()
