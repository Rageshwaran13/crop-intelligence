"""
Disease Classifier Training — MobileNetV3 on PlantVillage
Trains 15 crops × 5 diseases = 75 classes + healthy
"""
import os
from pathlib import Path

import torch
import torch.nn as nn
import torch.optim as optim
import yaml
from timm import create_model
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms
from tqdm import tqdm

ML_DIR = Path(__file__).resolve().parent

CONFIG = {
    "data_dir": str(ML_DIR / "data" / "PlantVillage"),
    "num_classes": None,  # auto-detected from dataset folders
    "batch_size": 32,
    "epochs": 30,
    "lr": 3e-4,
    "weight_decay": 1e-4,
    "img_size": 224,
    "model_name": "mobilenetv3_small_100",
    "pretrained": True,
    "device": "cuda" if torch.cuda.is_available() else "cpu",
    "save_dir": str(ML_DIR / "assets" / "models"),
    "class_map_path": str(ML_DIR / "assets" / "label_maps" / "disease_classes.yaml"),
}

def get_transforms(img_size, train=True):
    if train:
        return transforms.Compose([
            transforms.RandomResizedCrop(img_size, scale=(0.8, 1.0)),
            transforms.RandomHorizontalFlip(),
            transforms.RandomRotation(15),
            transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ])
    return transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])

def build_model(num_classes, model_name, pretrained):
    model = create_model(model_name, pretrained=pretrained, num_classes=num_classes)
    return model

def train_one_epoch(model, loader, criterion, optimizer, device):
    model.train()
    total_loss = 0
    correct = 0
    total = 0
    for images, labels in tqdm(loader, desc="Training"):
        images, labels = images.to(device), labels.to(device)
        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * images.size(0)
        _, preds = outputs.max(1)
        correct += (preds == labels).sum().item()
        total += labels.size(0)
    return total_loss / total, correct / total

@torch.no_grad()
def validate(model, loader, criterion, device):
    model.eval()
    total_loss = 0
    correct = 0
    total = 0
    for images, labels in tqdm(loader, desc="Validation"):
        images, labels = images.to(device), labels.to(device)
        outputs = model(images)
        loss = criterion(outputs, labels)
        total_loss += loss.item() * images.size(0)
        _, preds = outputs.max(1)
        correct += (preds == labels).sum().item()
        total += labels.size(0)
    return total_loss / total, correct / total

def main():
    cfg = CONFIG
    Path(cfg["save_dir"]).mkdir(parents=True, exist_ok=True)
    Path(cfg["class_map_path"]).parent.mkdir(parents=True, exist_ok=True)

    train_tf = get_transforms(cfg["img_size"], train=True)
    val_tf = get_transforms(cfg["img_size"], train=False)

    full_train_ds = datasets.ImageFolder(cfg["data_dir"], transform=train_tf)
    full_val_ds = datasets.ImageFolder(cfg["data_dir"], transform=val_tf)
    class_names = full_train_ds.classes
    cfg["num_classes"] = len(class_names)
    with open(cfg["class_map_path"], "w", encoding="utf-8") as f:
        yaml.dump({i: name for i, name in enumerate(class_names)}, f)

    total_len = len(full_train_ds)
    train_size = int(0.8 * total_len)
    indices = torch.randperm(total_len, generator=torch.Generator().manual_seed(42)).tolist()
    train_ds = Subset(full_train_ds, indices[:train_size])
    val_ds = Subset(full_val_ds, indices[train_size:])

    use_cuda = cfg["device"] == "cuda"
    num_workers = 0 if os.name == "nt" else 4
    train_loader = DataLoader(train_ds, batch_size=cfg["batch_size"], shuffle=True, num_workers=num_workers, pin_memory=use_cuda)
    val_loader = DataLoader(val_ds, batch_size=cfg["batch_size"], shuffle=False, num_workers=num_workers, pin_memory=use_cuda)

    model = build_model(cfg["num_classes"], cfg["model_name"], cfg["pretrained"]).to(cfg["device"])
    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
    optimizer = optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=cfg["epochs"])

    best_acc = 0
    for epoch in range(cfg["epochs"]):
        print(f"\nEpoch {epoch+1}/{cfg['epochs']}")
        train_loss, train_acc = train_one_epoch(model, train_loader, criterion, optimizer, cfg["device"])
        val_loss, val_acc = validate(model, val_loader, criterion, cfg["device"])
        scheduler.step()
        print(f"Train: loss={train_loss:.4f} acc={train_acc:.4f} | Val: loss={val_loss:.4f} acc={val_acc:.4f}")

        if val_acc > best_acc:
            best_acc = val_acc
            torch.save({
                "model_state": model.state_dict(),
                "config": cfg,
                "class_names": class_names,
                "epoch": epoch,
                "val_acc": val_acc
            }, f"{cfg['save_dir']}/disease_mobilenetv3_best.pt")
            print(f"Saved best model (acc={val_acc:.4f})")

    # Export ONNX for edge deployment
    model.eval()
    dummy = torch.randn(1, 3, cfg["img_size"], cfg["img_size"]).to(cfg["device"])
    torch.onnx.export(model, dummy, f"{cfg['save_dir']}/disease_mobilenetv3.onnx",
                      input_names=["input"], output_names=["output"],
                      dynamic_axes={"input": {0: "batch"}, "output": {0: "batch"}},
                      opset_version=17)
    print(f"Exported ONNX to {cfg['save_dir']}/disease_mobilenetv3.onnx")

if __name__ == "__main__":
    main()
