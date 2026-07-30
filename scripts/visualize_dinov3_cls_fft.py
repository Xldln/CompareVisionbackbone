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

from visualize_dinov3 import (
    ImageFeatures,
    extract_tokens,
    list_images,
    load_model,
    normalize_rows,
    parse_crop,
    parse_scales,
    preprocess_image,
    render_overview,
    render_retrieval,
    resolve_device,
    upsample_patch_map,
)


@dataclass
class ClsComparisonFeatures:
    base: ImageFeatures
    processed_cls_token: np.ndarray


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Compare raw DINOv3 CLS retrieval against an FFT/Gaussian processed "
            "CLS-like global feature derived from patch tokens."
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
        default=Path("outputs/dinov3_cls_fft_viz"),
        help="Where visualizations and similarity matrices are written.",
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
        help="Comma-separated fixed square input sizes, for example: 512,1024,1536.",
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
        help="Patch query coordinates for the inherited patch overview visualizations.",
    )
    parser.add_argument(
        "--crop",
        default=None,
        help="Optional crop box on the original image before resizing, formatted as x1,y1,x2,y2.",
    )
    parser.add_argument(
        "--kernel-size",
        type=int,
        default=129,
        help="Odd Gaussian kernel size used on the feature-dimension FFT axis.",
    )
    parser.add_argument(
        "--sigma",
        type=float,
        default=16.0,
        help="Gaussian sigma used on the feature-dimension FFT axis.",
    )
    parser.add_argument(
        "--eps",
        type=float,
        default=1e-6,
        help="Small denominator clamp for the FFT difference ratio.",
    )
    return parser.parse_args()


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


def gaussian_kernel_1d(
    feature_dim: int,
    kernel_size: int,
    sigma: float,
    *,
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    if kernel_size <= 0:
        raise ValueError(f"kernel_size must be positive, got {kernel_size}.")
    if sigma <= 0:
        raise ValueError(f"sigma must be positive, got {sigma}.")

    kernel_size = min(kernel_size, feature_dim)
    coords = torch.arange(feature_dim, device=device, dtype=dtype)
    center = (feature_dim - 1) / 2.0
    distances = coords - center
    half_width = kernel_size / 2.0
    mask = distances.abs() <= half_width
    kernel = torch.exp(-0.5 * (distances / sigma) ** 2)
    kernel = torch.where(mask, kernel, torch.zeros_like(kernel))
    return kernel.view(1, 1, feature_dim)


def make_fft_processed_cls(
    patch_tokens: torch.Tensor,
    kernel_size: int,
    sigma: float,
    eps: float,
) -> torch.Tensor:
    if patch_tokens.ndim == 2:
        patch_tokens = patch_tokens.unsqueeze(0)
    if patch_tokens.ndim != 3:
        raise ValueError(f"Expected patch tokens with shape (B, N, D), got {tuple(patch_tokens.shape)}")

    x_detach = patch_tokens.detach()
    x = torch.fft.fft(patch_tokens, dim=-1)
    gs_k = gaussian_kernel_1d(
        patch_tokens.shape[-1],
        kernel_size,
        sigma,
        device=patch_tokens.device,
        dtype=patch_tokens.real.dtype,
    )
    x = torch.fft.fftshift(x, dim=-1)
    x = x * gs_k
    x = torch.fft.ifftshift(x, dim=-1)
    x = torch.fft.ifft(x, dim=-1).real

    diff = x_detach / torch.abs(x - x_detach).clamp_min(eps)
    _, indices = torch.topk(diff, k=1, dim=1, largest=True)
    sel_p = torch.gather(x_detach, 1, indices)
    return torch.mean(sel_p, dim=1)


def extract_tokens_with_processed_cls(
    model: torch.nn.Module,
    pixel_values: torch.Tensor,
    grid_size: tuple[int, int],
    kernel_size: int,
    sigma: float,
    eps: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    patch_tokens_np, cls_token_np = extract_tokens(model, pixel_values, grid_size)
    patch_tokens = torch.from_numpy(patch_tokens_np).to(pixel_values.device)
    processed_cls = make_fft_processed_cls(
        patch_tokens=patch_tokens,
        kernel_size=kernel_size,
        sigma=sigma,
        eps=eps,
    )[0]
    return (
        patch_tokens_np,
        cls_token_np,
        processed_cls.detach().cpu().numpy().astype(np.float32),
    )


def render_retrieval_comparison(
    features: list[ClsComparisonFeatures],
    raw_similarities: np.ndarray,
    processed_similarities: np.ndarray,
    query_index: int,
    topk: int,
    output_path: Path,
) -> None:
    raw_ranking = np.argsort(-raw_similarities)
    raw_ranking = [idx for idx in raw_ranking if idx != query_index][:topk]
    processed_ranking = np.argsort(-processed_similarities)
    processed_ranking = [idx for idx in processed_ranking if idx != query_index][:topk]

    panel_count = 1 + max(len(raw_ranking), len(processed_ranking))
    fig, axes = plt.subplots(2, panel_count, figsize=(4 * panel_count, 8))
    axes = np.atleast_2d(axes)

    query_base = features[query_index].base
    for row, title in enumerate(["Raw CLS", "FFT processed CLS"]):
        axes[row, 0].imshow(query_base.display_image)
        axes[row, 0].set_title(f"{title}\nQuery")
        axes[row, 0].axis("off")

    for plot_idx, match_idx in enumerate(raw_ranking, start=1):
        base = features[match_idx].base
        axes[0, plot_idx].imshow(base.display_image)
        axes[0, plot_idx].set_title(
            f"Top {plot_idx}\n{base.image_path.name}\nscale={base.scale} cos={raw_similarities[match_idx]:.3f}"
        )
        axes[0, plot_idx].axis("off")

    for plot_idx, match_idx in enumerate(processed_ranking, start=1):
        base = features[match_idx].base
        axes[1, plot_idx].imshow(base.display_image)
        axes[1, plot_idx].set_title(
            f"Top {plot_idx}\n{base.image_path.name}\nscale={base.scale} cos={processed_similarities[match_idx]:.3f}"
        )
        axes[1, plot_idx].axis("off")

    for row in range(2):
        for col in range(1 + len(raw_ranking if row == 0 else processed_ranking), panel_count):
            axes[row, col].axis("off")

    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def render_similarity_matrices(
    raw_matrix: np.ndarray,
    processed_matrix: np.ndarray,
    output_path: Path,
) -> None:
    diff_matrix = processed_matrix - raw_matrix
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))

    for ax, matrix, title, vmin, vmax, cmap in [
        (axes[0], raw_matrix, "Raw CLS similarity", -1.0, 1.0, "viridis"),
        (axes[1], processed_matrix, "FFT processed CLS similarity", -1.0, 1.0, "viridis"),
        (axes[2], diff_matrix, "Processed - raw", -1.0, 1.0, "coolwarm"),
    ]:
        im = ax.imshow(matrix, vmin=vmin, vmax=vmax, cmap=cmap)
        ax.set_title(title)
        ax.set_xlabel("Gallery index")
        ax.set_ylabel("Query index")
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def cls_patch_similarity_map(
    patch_tokens: np.ndarray,
    cls_token: np.ndarray,
    grid_size: tuple[int, int],
) -> np.ndarray:
    patch_norm = patch_tokens / np.linalg.norm(patch_tokens, axis=1, keepdims=True).clip(min=1e-8)
    cls_norm = cls_token / np.linalg.norm(cls_token).clip(min=1e-8)
    similarity = patch_norm @ cls_norm
    h_tokens, w_tokens = grid_size
    return similarity.reshape(h_tokens, w_tokens)


def render_cls_patch_similarity(
    item: ClsComparisonFeatures,
    output_path: Path,
) -> None:
    base = item.base
    raw_map = cls_patch_similarity_map(base.patch_tokens, base.cls_token, base.grid_size)
    processed_map = cls_patch_similarity_map(base.patch_tokens, item.processed_cls_token, base.grid_size)
    diff_map = processed_map - raw_map

    raw_image = upsample_patch_map(raw_map, base.resized_size)
    processed_image = upsample_patch_map(processed_map, base.resized_size)
    diff_image = upsample_patch_map(diff_map, base.resized_size)

    fig, axes = plt.subplots(1, 4, figsize=(16, 4))
    axes[0].imshow(base.display_image)
    axes[0].set_title("Input")
    axes[0].axis("off")

    axes[1].imshow(base.display_image)
    raw_heatmap = axes[1].imshow(raw_image, cmap="turbo", alpha=0.55, vmin=-1.0, vmax=1.0)
    axes[1].set_title("Raw CLS vs patch")
    axes[1].axis("off")
    fig.colorbar(raw_heatmap, ax=axes[1], fraction=0.046, pad=0.04)

    axes[2].imshow(base.display_image)
    processed_heatmap = axes[2].imshow(processed_image, cmap="turbo", alpha=0.55, vmin=-1.0, vmax=1.0)
    axes[2].set_title("FFT CLS vs patch")
    axes[2].axis("off")
    fig.colorbar(processed_heatmap, ax=axes[2], fraction=0.046, pad=0.04)

    axes[3].imshow(base.display_image)
    diff_heatmap = axes[3].imshow(diff_image, cmap="coolwarm", alpha=0.55, vmin=-1.0, vmax=1.0)
    axes[3].set_title("FFT - raw")
    axes[3].axis("off")
    fig.colorbar(diff_heatmap, ax=axes[3], fraction=0.046, pad=0.04)

    fig.suptitle(f"{base.image_path.name} | scale={base.scale}")
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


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
    print(f"[info] fft cls kernel_size={args.kernel_size} sigma={args.sigma} eps={args.eps}")
    model = load_model(args.weights, args.repo_dir, device)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    for scale in scales:
        print(f"[info] scale={scale}")
        all_features: list[ClsComparisonFeatures] = []
        for image_path in image_paths:
            print(f"[info] extracting features: {image_path} @ scale={scale}")
            pixel_values, display_image, grid_size, sample_name = preprocess_image(image_path, scale, crop_box)
            pixel_values = pixel_values.to(device)
            patch_tokens, cls_token, processed_cls_token = extract_tokens_with_processed_cls(
                model=model,
                pixel_values=pixel_values,
                grid_size=grid_size,
                kernel_size=args.kernel_size,
                sigma=args.sigma,
                eps=args.eps,
            )
            base_features = ImageFeatures(
                image_path=image_path,
                sample_name=sample_name,
                scale=scale,
                display_image=display_image,
                patch_tokens=patch_tokens,
                cls_token=cls_token,
                grid_size=grid_size,
                resized_size=display_image.shape[:2],
            )
            all_features.append(
                ClsComparisonFeatures(
                    base=base_features,
                    processed_cls_token=processed_cls_token,
                )
            )

        overview_dir = args.output_dir / f"overview_scale_{scale}"
        cls_patch_dir = args.output_dir / f"cls_patch_similarity_scale_{scale}"
        raw_retrieval_dir = args.output_dir / f"retrieval_raw_cls_scale_{scale}"
        processed_retrieval_dir = args.output_dir / f"retrieval_fft_cls_scale_{scale}"
        comparison_dir = args.output_dir / f"retrieval_compare_scale_{scale}"

        for item in all_features:
            render_overview(
                features=item.base,
                output_path=overview_dir / f"{item.base.sample_name}_overview.png",
                query_points=query_points,
            )
            render_cls_patch_similarity(
                item=item,
                output_path=cls_patch_dir / f"{item.base.sample_name}_cls_patch_similarity.png",
            )

        raw_features = normalize_rows(np.stack([item.base.cls_token for item in all_features], axis=0))
        processed_features = normalize_rows(np.stack([item.processed_cls_token for item in all_features], axis=0))
        raw_similarity_matrix = raw_features @ raw_features.T
        processed_similarity_matrix = processed_features @ processed_features.T

        plain_gallery = [item.base for item in all_features]
        for index, item in enumerate(all_features):
            topk = min(args.topk, max(0, len(all_features) - 1))
            render_retrieval(
                query_image=item.base.display_image,
                gallery=plain_gallery,
                similarities=raw_similarity_matrix[index],
                query_index=index,
                topk=topk,
                output_path=raw_retrieval_dir / f"{item.base.sample_name}_raw_cls_retrieval.png",
            )
            render_retrieval(
                query_image=item.base.display_image,
                gallery=plain_gallery,
                similarities=processed_similarity_matrix[index],
                query_index=index,
                topk=topk,
                output_path=processed_retrieval_dir / f"{item.base.sample_name}_fft_cls_retrieval.png",
            )
            render_retrieval_comparison(
                features=all_features,
                raw_similarities=raw_similarity_matrix[index],
                processed_similarities=processed_similarity_matrix[index],
                query_index=index,
                topk=topk,
                output_path=comparison_dir / f"{item.base.sample_name}_cls_compare.png",
            )

        np.save(args.output_dir / f"raw_cls_similarity_scale_{scale}.npy", raw_similarity_matrix)
        np.save(args.output_dir / f"fft_cls_similarity_scale_{scale}.npy", processed_similarity_matrix)
        render_similarity_matrices(
            raw_matrix=raw_similarity_matrix,
            processed_matrix=processed_similarity_matrix,
            output_path=args.output_dir / f"cls_similarity_matrices_scale_{scale}.png",
        )

    print(f"[done] wrote CLS comparison visualizations to {args.output_dir}")


if __name__ == "__main__":
    main()
