# Compare Vision Backbone Effect

## DINOv3 feature visualization

This repo now includes a minimal script for inspecting DINOv3 dense features on the remote-sensing images under `assets/`.

### Install

```bash
pip install -r requirements.txt
```

### Run

```bash
python scripts/visualize_dinov3.py
```

跑指定目录：

```bash
python scripts/visualize_dinov3.py --input-dir /path/to/your/images
```

Default behavior:

- reads every image under `assets/`
- loads `weights/dinov3/dinov3_vitl16_pretrain_sat493m-eadcf0ff.pth`
- writes outputs to `outputs/dinov3_viz/`
- uses the official SAT-493M normalization for DINOv3 satellite weights

Generated outputs:

- `overview/*_overview.png`: input image, patch PCA pseudo-color map, patch-to-patch similarity heatmaps
- `retrieval/*_retrieval.png`: nearest-neighbor retrieval results using the global feature
- `retrieval_similarity.npy`: cosine similarity matrix for the current image set

多尺度对比：

```bash
python scripts/visualize_dinov3.py --input assets/1.jpg --scales 512,1024,1536
```

这里的 `512,1024,1536` 表示三次独立推理，输入分别会被直接 resize 成
`512x512`、`1024x1024`、`1536x1536`。

裁块分析小目标：

```bash
python scripts/visualize_dinov3.py \
  --input assets/1.jpg \
  --scales 512,1024 \
  --crop 120,200,360,440
```

Useful flags:

```bash
python scripts/visualize_dinov3.py \
  --input assets/1.jpg \
  --scales 1024 \
  --topk 4 \
  --query-points 0.5,0.5;0.2,0.8;0.8,0.2
```

Notes:

- The script prefers a local clone at `thirdparty/dinov3/`. If that path does not exist, it falls back to `torch.hub` and fetches `facebookresearch/dinov3` from GitHub.
- DINOv3 ViT models expect image sizes that are multiples of patch size `16`; the script snaps each requested input size to the nearest smaller multiple of `16`.
- `--max-edge` is kept as a legacy single-scale alias. Prefer `--scales` for comparing detail retention across fixed input resolutions.

### Compare raw CLS and FFT-processed CLS

```bash
python scripts/visualize_dinov3_cls_fft.py --input assets --scales 512,1024
```

This writes raw CLS retrieval, FFT-processed CLS retrieval, side-by-side retrieval comparisons, and similarity-matrix comparisons under `outputs/dinov3_cls_fft_viz/`.
The processed global feature is derived from patch tokens with the FFT/Gaussian/top-k logic in the script.
It also writes `cls_patch_similarity_scale_*/*_cls_patch_similarity.png`, which overlays raw CLS-to-patch similarity, FFT CLS-to-patch similarity, and their difference on each image.

## C-RADIOv4 feature visualization

This repo also includes a matching script for NVIDIA `C-RADIOv4-SO400M`, using the local Hugging Face model files under `weights/nvidia/C-RADIOv4-SO400M/`.

### Run

```bash
python scripts/visualize_cradio.py
```

指定目录：

```bash
python scripts/visualize_cradio.py --input-dir /path/to/your/images
```

多尺度对比：

```bash
python scripts/visualize_cradio.py --input assets/1.jpg --scales 512,1024
```

裁块分析小目标：

```bash
python scripts/visualize_cradio.py \
  --input assets/1.jpg \
  --crop 120,200,360,440 \
  --scales 512,1024
```

Default behavior:

- reads every image under `assets/`
- loads the local model from `weights/nvidia/C-RADIOv4-SO400M/`
- writes outputs to `outputs/cradio_v4_viz/`
- uses the model's native `[0,1]` image input path instead of manual mean/std normalization

Generated outputs:

- `overview_scale_*/*.png`: input image, patch PCA pseudo-color map, patch-to-patch similarity heatmaps
- `retrieval_scale_*/*.png`: nearest-neighbor retrieval results using the summary feature
- `retrieval_similarity_scale_*.npy`: cosine similarity matrix for each tested input size
