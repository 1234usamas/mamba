# Standalone Mamba Crack Segmenter

This repository implements the **Option A component test** from the research brief: a standalone Mamba segmenter for underwater crack images. Training follows the light-propagation, multi-scale, and curvature-loss recipe in Ai et al., *Algorithms* 2025. Reported numbers are for this Mamba segmenter.

## Method

The segmenter is still the standalone Mamba model: learned-offset DSConv, SS2D, gated bottleneck convolution, and a sigmoid head. Training adds the three underwater-crack methods from Ai et al., *Algorithms* 2025 ([10.3390/a18080462](https://doi.org/10.3390/a18080462)):

- **Light propagation correction**, applied to every split before normalization. Depth is estimated from red-versus-green attenuation. Beer-Lambert inversion uses `c(green) = 0.2 m^-1`, a faster red attenuation, and a gain cap of 5×. A Henyey-Greenstein wide-angle term removes depth-dependent haze, then luminance histogram equalization restores contrast.
- **Multi-scale decoder.** Full-resolution Mamba features are kept. An ASPP bottleneck uses dilation rates `6, 12, 18`, skip connections restore encoder detail, and softmax scale weights fuse the decoder levels.
- **Curvature-guided loss.** The segmentation term stays `0.5 * softDice + 0.5 * clDice`. Image curvature up-weights boundary BCE with `λ1 = 0.35`. The spatial gradient of predicted curvature regularizes boundaries with `λ2 = 0.04`.

The split is unchanged: 70/15/15 at image level with seed `42`, before augmentation. Images are resized to `512x512` (bilinear for RGB, nearest for masks). Mean and standard deviation are computed once on the corrected training split.

Training augmentation is a random rotation from `0, 90, 180, 270` degrees, horizontal and vertical flips, and a brightness gain from `0.8` to `1.2`. Validation and test are not augmented.

The SS2D module reports `mamba_backend`. The CPU backend is `fallback_backend`: a state-size-aware diagonal SSM recurrence. It is not a GRU and it is not the official CUDA selective scan. Betti error is evaluation-only. Crack detection accuracy is crack recall, `TP / (TP + FN)`. Scale bins use mean crack width (area / skeleton length): small `< 3 px`, medium `< 8 px`, large otherwise.

## Setup

Use Python 3.10-3.13 for the official PyTorch and `mamba-ssm` wheels on most CUDA systems. Python 3.14 may not yet have compatible wheels.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pip install -e .
```

The official `mamba-ssm` CUDA extension is optional. On a CUDA development machine with `nvcc`, install it separately with `python -m pip install -r requirements-cuda.txt`. When installed, the model auto-detects the fast backend and logs `backend = "mamba_ssm"`.

SS2D backend policy:
- `mamba_ssm` is the production path for full-scale training.
- The pure-PyTorch fallback is sequential and intentionally slower. To allow full-resolution inputs without an impractical full-resolution recurrence, it adaptively pools SS2D features to at most 256 scan tokens and upsamples the result. This changes the fallback model's scan resolution; use `mamba_ssm` for the full-resolution scan path.
- Any result produced by the fallback must be labeled as a `fallback_backend`, not as `mamba_ssm`.
- The fallback scan is still intended for small/debug runs, not production speed benchmarks.
- The per-stage depth is an explicit implementation choice and should be set deliberately (for example, depth = 1 or 2) rather than inferred implicitly.

The expected dataset layout is:

```text
under-crack-images/
  images/crack0001.jpg
  labels/crack0001.png
```

## Train

```powershell
python train.py --config config.yaml
```

The default configuration uses 512x512 images, batch size 4, and AdamW. The learning rate warms up over 2 epochs to `2e-4`, then follows cosine annealing for up to 120 epochs. A 12-epoch raster warmup runs before snake scan. On CUDA, mixed precision is on and gradients are clipped to 1.0. Each epoch prints loss, accuracy, IoU, Dice, clDice, crack F1, precision, recall, crack detection accuracy, and Betti error, plus validation IoU for small, medium, and large cracks. Metrics are saved to `runs/mamba_segmenter/epoch_results.csv` and TensorBoard. The best checkpoint, chosen by validation clDice, is `runs/mamba_segmenter/best.pt`. Training stops early when validation clDice does not improve for 20 epochs.

### Run on Google Colab GPU

Open [`colab_train.ipynb`](colab_train.ipynb) in Google Colab, select a GPU runtime (**Runtime → Change runtime type → GPU**), and run the notebook cells from top to bottom. It clones this repository, installs the dependencies, extracts the included `under-crack-images.zip`, and trains using the GPU. Mounting Google Drive lets the notebook save checkpoints, epoch results, and evaluation outputs under `MyDrive/mamba_segmenter` so they remain available after the Colab session ends.

The model automatically uses the available Mamba backend. If the optional `mamba-ssm` CUDA extension is unavailable, it uses the documented PyTorch fallback; TensorBoard records the backend used.

Useful ablations:

```powershell
python train.py --no-snake-scan
python train.py --no-dsconv
python train.py --no-cldice
python train.py --no-light
python train.py --no-multiscale
python train.py --no-curvature
```

## Evaluate

```powershell
python evaluate.py --checkpoint runs/mamba_segmenter/best.pt
```

Evaluation writes per-image overlap metrics, foreground/background class metrics, crack detection accuracy, Betti error, IoU by crack width, measured inference FPS, a YAML summary, and a side-by-side test gallery. The headline topology result is `betti_error`; IoU, F1/Dice, precision, recall, crack detection accuracy, and clDice are reported alongside it.

## Notes

The earlier `preprocess_dataset.py` utility creates an offline 224x224 expanded dataset for exploratory use. It is not used by this research protocol, which intentionally applies the exact transforms on the fly after splitting.
