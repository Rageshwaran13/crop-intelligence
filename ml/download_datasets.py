"""
Download PlantVillage (disease) and IP102 (pest) datasets
Called by: python ml/download_datasets.py
Reads: None (downloads from URLs)
Writes: data/plantvillage/, data/ip102/, data/plantvillage_organized/, data/ip102_yolo/
No existing file serves this purpose

NOTE: Dataset URLs change frequently. This script provides multiple fallback URLs.
If all fail, download manually from:
- PlantVillage: https://www.kaggle.com/datasets/emmarex/plantdisease or https://github.com/spMohanty/PlantVillage-Dataset
- IP102: https://github.com/xiaozhiwen/IP102-Dataset/releases
"""
import os
import zipfile
import requests
from pathlib import Path
from tqdm import tqdm

DATA_DIR = Path("data")
DATA_DIR.mkdir(exist_ok=True)

# Multiple fallback URLs for each dataset
PLANTVILLAGE_URLS = [
    "https://github.com/spMohanty/PlantVillage-Dataset/archive/refs/heads/master.zip",
    "https://data.mendeley.com/public-files/datasets/tywbtsjrjv/files/f9190e5c-d2af-4479-8b87-0e4a2e4e4e5e/file_downloaded",
]

IP102_URLS = [
    "https://github.com/xiaozhiwen/IP102-Dataset/releases/download/v1.0/IP102.zip",
    "https://huggingface.co/datasets/xiaozhiwen/IP102/resolve/main/IP102.zip",
]

DATASETS = {
    "plantvillage": {
        "urls": PLANTVILLAGE_URLS,
        "dest": DATA_DIR / "plantvillage.zip",
        "extract_to": DATA_DIR / "plantvillage",
        "size_mb": 800,
    },
    "ip102": {
        "urls": IP102_URLS,
        "dest": DATA_DIR / "ip102.zip",
        "extract_to": DATA_DIR / "ip102",
        "size_mb": 2000,
    },
}

def download_file(urls, dest, expected_mb):
    if dest.exists():
        print(f"✓ {dest.name} already exists")
        return True
    for i, url in enumerate(urls):
        print(f"Trying URL {i+1}/{len(urls)}: {url[:80]}...")
        try:
            resp = requests.get(url, stream=True, timeout=300, allow_redirects=True)
            if resp.status_code == 200:
                total = int(resp.headers.get("content-length", 0))
                with open(dest, "wb") as f, tqdm(total=total, unit="B", unit_scale=True) as pbar:
                    for chunk in resp.iter_content(chunk_size=8192):
                        f.write(chunk)
                        pbar.update(len(chunk))
                print(f"✓ Downloaded from URL {i+1}")
                return True
            else:
                print(f"  HTTP {resp.status_code}")
        except Exception as e:
            print(f"  Error: {e}")
    print(f"✗ All URLs failed for {dest.name}")
    return False

def extract_zip(zip_path, extract_to):
    if extract_to.exists() and any(extract_to.iterdir()):
        print(f"✓ {extract_to.name} already extracted")
        return
    print(f"Extracting {zip_path.name}...")
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(extract_to)
    print(f"Extracted to {extract_to}")

def organize_plantvillage(src):
    dst = DATA_DIR / "plantvillage_organized"
    if dst.exists():
        print("✓ PlantVillage already organized")
        return
    print("Organizing PlantVillage...")
    dst.mkdir(parents=True)
    found = False
    for pattern in ["*/color/*", "**/*.jpg", "**/*.JPG", "**/*.png"]:
        for class_dir in src.glob(pattern):
            if class_dir.is_dir():
                class_name = class_dir.name
                (dst / class_name).mkdir(parents=True, exist_ok=True)
                for img in class_dir.glob("*.jpg"):
                    img.rename(dst / class_name / img.name)
                for img in class_dir.glob("*.JPG"):
                    img.rename(dst / class_name / img.name)
                for img in class_dir.glob("*.png"):
                    img.rename(dst / class_name / img.name)
                found = True
            elif class_dir.is_file() and class_dir.suffix.lower() in [".jpg", ".jpeg", ".png"]:
                class_name = class_dir.parent.name
                (dst / class_name).mkdir(parents=True, exist_ok=True)
                class_dir.rename(dst / class_name / class_dir.name)
                found = True
    if not found:
        print("Warning: Could not find images in expected structure")
    print(f"Organized {len(list(dst.iterdir()))} classes")

def organize_ip102(src):
    dst = DATA_DIR / "ip102_yolo"
    if dst.exists():
        print("✓ IP102 already organized")
        return
    print("Organizing IP102...")
    dst.mkdir(parents=True)
    (dst / "images" / "train").mkdir(parents=True)
    (dst / "images" / "val").mkdir(parents=True)
    (dst / "labels" / "train").mkdir(parents=True)
    (dst / "labels" / "val").mkdir(parents=True)
    print("IP102 requires manual annotation conversion to YOLO format")
    print("See: https://github.com/xiaozhiwen/IP102-Dataset")

def main():
    success = 0
    for name, info in DATASETS.items():
        if download_file(info["urls"], info["dest"], info["size_mb"]):
            extract_zip(info["dest"], info["extract_to"])
            success += 1

    if success > 0:
        organize_plantvillage(DATA_DIR / "plantvillage" / "raw" / "color")
        organize_ip102(DATA_DIR / "ip102")

    print("\nDone! Next steps:")
    print("1. Verify data/plantvillage_organized has 75 class folders")
    print("2. Convert IP102 annotations to YOLO format in data/ip102_yolo/")
    print("3. Run: python ml/train_disease.py")
    print("4. Run: python ml/train_pest.py")
    if success == 0:
        print("\n⚠ All downloads failed. Manual download required:")
        print("  PlantVillage: https://www.kaggle.com/datasets/emmarex/plantdisease")
        print("  IP102: https://github.com/xiaozhiwen/IP102-Dataset/releases")

if __name__ == "__main__":
    main()