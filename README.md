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

Generated outputs:

- `overview/*_overview.png`: input image, patch PCA pseudo-color map, patch-to-patch similarity heatmaps
- `retrieval/*_retrieval.png`: nearest-neighbor retrieval results using the global feature
- `retrieval_similarity.npy`: cosine similarity matrix for the current image set

Useful flags:

```bash
python scripts/visualize_dinov3.py \
  --input assets/1.jpg \
  --max-edge 1024 \
  --topk 4 \
  --query-points 0.5,0.5;0.2,0.8;0.8,0.2
```

Notes:

- The script prefers a local clone at `thirdparty/dinov3/`. If that path does not exist, it falls back to `torch.hub` and fetches `facebookresearch/dinov3` from GitHub.
- DINOv3 ViT models expect image sizes that are multiples of patch size `16`; the script resizes images accordingly before inference.
