import numpy as np
import SimpleITK as sitk
import json
import time
import torch
from pathlib import Path
from scipy.spatial import cKDTree
from scipy.ndimage import binary_erosion

data_dir = Path("/data2/home/adezaf/toothfairy/dataset/Dataset112_ToothFairy2")
nnunet_preds = Path("/data2/home/adezaf/toothfairy/experiment/nnunet_predictions")
swin_model_path = Path("/data2/home/adezaf/toothfairy/experiment/swinunetr/best_model.pth")

# Use same 13 F-case val split as SwinUNETR training
images = sorted((data_dir / "imagesTr").glob("ToothFairy2F_*_0000.mha"))
labels_dir = data_dir / "labelsTr"
np.random.seed(42)
idx = np.random.permutation(len(images))
val_indices = idx[50:]
val_cases = [images[i] for i in val_indices]
print(f"Evaluating on {len(val_cases)} F validation cases")

def compute_dice_per_class(pred, gt, num_classes):
    dices = []
    for c in range(1, num_classes):
        p = (pred == c)
        g = (gt == c)
        if not g.any() and not p.any():
            continue
        if not g.any():
            dices.append(0.0)
            continue
        inter = np.sum(p & g)
        total = np.sum(p) + np.sum(g)
        dices.append(2 * inter / (total + 1e-8))
    return np.mean(dices) if dices else 0.0

def compute_hd95(pred, gt, spacing=(0.3, 0.3, 0.3)):
    p = (pred > 0).astype(np.uint8)
    g = (gt > 0).astype(np.uint8)
    if not p.any() and not g.any():
        return 0.0
    if not p.any() or not g.any():
        return float('inf')
    pb = p ^ binary_erosion(p).astype(np.uint8)
    gb = g ^ binary_erosion(g).astype(np.uint8)
    pp = np.argwhere(pb) * spacing
    gp = np.argwhere(gb) * spacing
    if len(pp) == 0 or len(gp) == 0:
        return float('inf')
    d1, _ = cKDTree(gp).query(pp)
    d2, _ = cKDTree(pp).query(gp)
    return max(np.percentile(d1, 95), np.percentile(d2, 95))

with open(data_dir / "dataset.json") as f:
    num_classes = len(json.load(f)["labels"])

# ==========================================
# Evaluate nnU-Net
# ==========================================
print("\n=== Evaluating nnU-Net ===")
nnunet_dices = []
nnunet_hd95s = []
for img_path in val_cases:
    case_id = img_path.name.replace("_0000.mha", "")
    pred_path = nnunet_preds / f"{case_id}.mha"
    gt_path = labels_dir / f"{case_id}.mha"
    
    if not pred_path.exists():
        print(f"  Skip {case_id}: no prediction")
        continue
    
    pred = sitk.GetArrayFromImage(sitk.ReadImage(str(pred_path)))
    gt = sitk.GetArrayFromImage(sitk.ReadImage(str(gt_path)))
    
    dice = compute_dice_per_class(pred, gt, num_classes)
    hd95 = compute_hd95(pred, gt)
    nnunet_dices.append(dice)
    nnunet_hd95s.append(hd95)
    print(f"  {case_id}: Dice={dice:.4f}, HD95={hd95:.2f}")

# ==========================================
# Evaluate SwinUNETR
# ==========================================
print("\n=== Evaluating SwinUNETR ===")
from monai.networks.nets import SwinUNETR
from monai.transforms import (
    Compose, LoadImaged, EnsureChannelFirstd,
    ScaleIntensityRanged, EnsureTyped
)

device = torch.device("cuda:1")
model = SwinUNETR(in_channels=1, out_channels=num_classes,
                  feature_size=24, use_v2=True).to(device)
model.load_state_dict(torch.load(str(swin_model_path), map_location=device))
model.eval()

swin_dices = []
swin_hd95s = []
swin_times = []

for img_path in val_cases:
    case_id = img_path.name.replace("_0000.mha", "")
    gt_path = labels_dir / f"{case_id}.mha"
    
    img_sitk = sitk.ReadImage(str(img_path))
    img_arr = sitk.GetArrayFromImage(img_sitk).astype(np.float32)
    gt = sitk.GetArrayFromImage(sitk.ReadImage(str(gt_path)))
    
    # Normalize same as training
    img_arr = np.clip(img_arr, -992, 3513)
    img_arr = (img_arr - (-992)) / (3513 - (-992))
    
    # Patch-based inference (to avoid OOM)
    pred_vol = np.zeros_like(gt, dtype=np.int64)
    count_vol = np.zeros_like(gt, dtype=np.float32)
    patch = 96
    stride = 64
    
    t0 = time.time()
    with torch.no_grad():
        for z in range(0, img_arr.shape[0] - patch + 1, stride):
            for y in range(0, img_arr.shape[1] - patch + 1, stride):
                for x in range(0, img_arr.shape[2] - patch + 1, stride):
                    p = img_arr[z:z+patch, y:y+patch, x:x+patch]
                    t = torch.from_numpy(p).unsqueeze(0).unsqueeze(0).to(device)
                    out = model(t)
                    pred_patch = torch.argmax(out, dim=1).cpu().numpy()[0]
                    pred_vol[z:z+patch, y:y+patch, x:x+patch] = pred_patch
                    count_vol[z:z+patch, y:y+patch, x:x+patch] += 1
    inf_time = time.time() - t0
    
    dice = compute_dice_per_class(pred_vol, gt, num_classes)
    hd95 = compute_hd95(pred_vol, gt)
    swin_dices.append(dice)
    swin_hd95s.append(hd95)
    swin_times.append(inf_time)
    print(f"  {case_id}: Dice={dice:.4f}, HD95={hd95:.2f}, Time={inf_time:.1f}s")

# ==========================================
# Print comparison table
# ==========================================
valid_hd_nn = [h for h in nnunet_hd95s if h != float('inf')]
valid_hd_sw = [h for h in swin_hd95s if h != float('inf')]

print(f"\n{'='*60}")
print(f"  RESULTS COMPARISON (on {len(val_cases)} F validation cases)")
print(f"{'='*60}")
print(f"{'Model':<15} {'Dice':>10} {'HD95 (mm)':>12} {'Params':>12} {'Time (s)':>10}")
print(f"{'-'*60}")
print(f"{'nnU-Net':<15} {np.mean(nnunet_dices):>10.4f} {np.mean(valid_hd_nn):>12.2f} {'~31M':>12} {'N/A':>10}")
print(f"{'SwinUNETR':<15} {np.mean(swin_dices):>10.4f} {np.mean(valid_hd_sw):>12.2f} {'18.3M':>12} {np.mean(swin_times):>10.1f}")
print(f"{'='*60}")

# Save results
results = {
    "nnunet": {"mean_dice": float(np.mean(nnunet_dices)), "std_dice": float(np.std(nnunet_dices)),
               "mean_hd95": float(np.mean(valid_hd_nn)), "per_case": nnunet_dices},
    "swinunetr": {"mean_dice": float(np.mean(swin_dices)), "std_dice": float(np.std(swin_dices)),
                  "mean_hd95": float(np.mean(valid_hd_sw)), "per_case": swin_dices,
                  "mean_time": float(np.mean(swin_times)), "params": 18347894}
}
with open("/data2/home/adezaf/toothfairy/experiment/comparison_results.json", "w") as f:
    json.dump(results, f, indent=2)
print("\nResults saved to comparison_results.json")
