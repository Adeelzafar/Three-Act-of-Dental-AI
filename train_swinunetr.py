import torch
import json
import numpy as np
import time
from pathlib import Path
from monai.networks.nets import SwinUNETR
from monai.losses import DiceCELoss
from monai.data import CacheDataset, DataLoader
from monai.transforms import (
    Compose, LoadImaged, EnsureChannelFirstd,
    ScaleIntensityRanged, RandCropByPosNegLabeld,
    RandFlipd, EnsureTyped
)

data_dir = Path("/data2/home/adezaf/toothfairy/dataset/Dataset112_ToothFairy2")
save_dir = Path("/data2/home/adezaf/toothfairy/experiment/swinunetr")
save_dir.mkdir(parents=True, exist_ok=True)

with open(data_dir / "dataset.json") as f:
    num_classes = len(json.load(f)["labels"])
print(f"Classes: {num_classes}")

images = sorted((data_dir / "imagesTr").glob("ToothFairy2F_*_0000.mha"))
labels = sorted((data_dir / "labelsTr").glob("ToothFairy2F_*.mha"))
print(f"F-cases: {len(images)} images, {len(labels)} labels")

np.random.seed(42)
idx = np.random.permutation(len(images))
n_train = 50
train_files = [{"image": str(images[i]), "label": str(labels[i])} for i in idx[:n_train]]
val_files = [{"image": str(images[i]), "label": str(labels[i])} for i in idx[n_train:]]
print(f"Split: {len(train_files)} train, {len(val_files)} val")

patch_size = (96, 96, 96)

train_transforms = Compose([
    LoadImaged(keys=["image", "label"]),
    EnsureChannelFirstd(keys=["image", "label"]),
    ScaleIntensityRanged(keys=["image"], a_min=-992, a_max=3513, b_min=0, b_max=1, clip=True),
    RandCropByPosNegLabeld(keys=["image", "label"], label_key="label",
                           spatial_size=patch_size, pos=2, neg=1, num_samples=2),
    RandFlipd(keys=["image", "label"], prob=0.5, spatial_axis=0),
    RandFlipd(keys=["image", "label"], prob=0.5, spatial_axis=1),
    EnsureTyped(keys=["image", "label"]),
])

val_transforms = Compose([
    LoadImaged(keys=["image", "label"]),
    EnsureChannelFirstd(keys=["image", "label"]),
    ScaleIntensityRanged(keys=["image"], a_min=-992, a_max=3513, b_min=0, b_max=1, clip=True),
    RandCropByPosNegLabeld(keys=["image", "label"], label_key="label",
                           spatial_size=patch_size, pos=2, neg=1, num_samples=4),
    EnsureTyped(keys=["image", "label"]),
])

print("Loading training data...")
train_ds = CacheDataset(train_files, train_transforms, cache_rate=0.3, num_workers=4)
print("Loading validation data...")
val_ds = CacheDataset(val_files, val_transforms, cache_rate=0.5, num_workers=2)
train_loader = DataLoader(train_ds, batch_size=1, shuffle=True, num_workers=4)
val_loader = DataLoader(val_ds, batch_size=1, shuffle=False, num_workers=2)

device = torch.device("cuda")
model = SwinUNETR(in_channels=1, out_channels=num_classes,
                  feature_size=24, use_v2=True).to(device)
params = sum(p.numel() for p in model.parameters())
print(f"Parameters: {params:,}")

loss_fn = DiceCELoss(to_onehot_y=True, softmax=True)
optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-5)
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=250)

best_loss = float("inf")
for epoch in range(250):
    model.train()
    epoch_loss = 0
    t0 = time.time()
    for batch in train_loader:
        imgs = batch["image"].to(device)
        labs = batch["label"].to(device)
        out = model(imgs)
        loss = loss_fn(out, labs)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        epoch_loss += loss.item()
    scheduler.step()
    avg_loss = epoch_loss / len(train_loader)
    epoch_time = time.time() - t0

    if (epoch + 1) % 10 == 0:
        model.eval()
        val_loss = 0
        with torch.no_grad():
            for vb in val_loader:
                vi = vb["image"].to(device)
                vl = vb["label"].to(device)
                vo = model(vi)
                vl_loss = loss_fn(vo, vl)
                val_loss += vl_loss.item()
        val_loss /= len(val_loader)
        print(f"Epoch {epoch+1}/250 | Train Loss: {avg_loss:.4f} | Val Loss: {val_loss:.4f} | Time: {epoch_time:.0f}s")
        if val_loss < best_loss:
            best_loss = val_loss
            torch.save(model.state_dict(), str(save_dir / "best_model.pth"))
            print(f"  -> Best model saved!")
    elif (epoch + 1) % 25 == 0:
        print(f"Epoch {epoch+1}/250 | Train Loss: {avg_loss:.4f} | Time: {epoch_time:.0f}s")

print(f"\nDone! Best Val Loss: {best_loss:.4f}")
torch.save(model.state_dict(), str(save_dir / "final_model.pth"))
print(f"Parameters: {params:,}")
