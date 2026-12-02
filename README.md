# SOTA Baselines for Binary Medical Segmentation

Train the paper’s comparison baselines on **your own dataset** with a single data layout and one sequential command.

| Model id | Architecture | Setup |
|----------|--------------|--------|
| `unet` | U-Net (ResNet-34, ImageNet) | pip only |
| `transunet` | R50 + Transformer bottleneck | pip only |
| `swinunet` | SwinUNETR-2D (MONAI) | pip only |
| `vimunet` | Vision-Mamba U-Net | + `mamba-ssm`, ImageNet backbone `.pth` |
| `msvmunet` | MSVM-UNet-Tiny | + clone official MSVM-UNet repo |

Protocol (default): **5-fold**, BCE+Dice, strong aug, TTA, threshold tuning — same style as our BUSI experiments.

---

## 1. Install

```bash
git clone <this-repo>
cd SOTA-Baselines
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

---

## 2. Prepare data (image + mask)

```text
my_data/
  images/   *.png|jpg|tif
  masks/    same filename stems (binary masks)
```

See [`examples/DATASET_LAYOUT.md`](examples/DATASET_LAYOUT.md). BUSI `benign/` + `malignant/` folders also work.

---

## 3. Train all easy models in sequence

```bash
python run_all.py \
  --data-root /path/to/my_data \
  --models unet,transunet,swinunet \
  --output-dir runs/sota_mydata \
  --epochs 80 --n-folds 5 --gpu 0
```

Outputs:

```text
runs/sota_mydata/
  leaderboard.json
  unet/fold0/best.pth ... summary.json
  transunet/...
  swinunet/...
```

---

## 4. Train one model

```bash
python train.py --model unet --data-root /path/to/my_data --output-dir runs/sota_mydata
```

---

## 5. Optional heavier baselines

**ViM-UNet**

```bash
export VIM_BACKBONE=/path/to/vmamba_small_imagenet.pth
pip install mamba-ssm causal-conv1d   # CUDA build
python train.py --model vimunet --data-root /path/to/my_data --vim-backbone "$VIM_BACKBONE"
```

**MSVM-UNet**

```bash
git clone https://github.com/nifwlbb123/MSVM-UNet /path/to/MSVM-UNet
export MSVM_UNET_ROOT=/path/to/MSVM-UNet
# place the ImageNet VMamba-Tiny ckpt expected by that repo
python train.py --model msvmunet --data-root /path/to/my_data --msvm-root "$MSVM_UNET_ROOT"
```

---

## 6. Inference

```bash
python predict.py \
  --model unet \
  --checkpoint runs/sota_mydata/unet/fold0/best.pth \
  --image /path/to/case.png \
  --out outputs/mask.png
```

---

## Cite

If these baselines help your paper, please cite the AIM-UNet paper and the original baseline papers (U-Net, TransUNet, Swin-Unet / SwinUNETR, ViM-UNet / VMamba, MSVM-UNet).

Code companion: https://github.com/MT-Chuyen/AIM-UNet
