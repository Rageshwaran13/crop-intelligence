"""
Download Piper TTS models for 8 Indic languages + English
Run: python ml/download_tts.py
Models from: https://github.com/rhasspy/piper/releases
"""
import os
import requests
from pathlib import Path
from tqdm import tqdm

TTS_DIR = Path("assets/tts")
TTS_DIR.mkdir(parents=True, exist_ok=True)

MODELS = {
    "en": {
        "url": "https://github.com/rhasspy/piper/releases/download/v1.0.0/en_US-lessac-medium.onnx",
        "config_url": "https://github.com/rhasspy/piper/releases/download/v1.0.0/en_US-lessac-medium.onnx.json",
    },
    "hi": {
        "url": "https://github.com/rhasspy/piper/releases/download/v1.0.0/hi_IN-google-medium.onnx",
        "config_url": "https://github.com/rhasspy/piper/releases/download/v1.0.0/hi_IN-google-medium.onnx.json",
    },
    "bn": {
        "url": "https://github.com/rhasspy/piper/releases/download/v1.0.0/bn_BD-google-medium.onnx",
        "config_url": "https://github.com/rhasspy/piper/releases/download/v1.0.0/bn_BD-google-medium.onnx.json",
    },
    "ta": {
        "url": "https://github.com/rhasspy/piper/releases/download/v1.0.0/ta_IN-google-medium.onnx",
        "config_url": "https://github.com/rhasspy/piper/releases/download/v1.0.0/ta_IN-google-medium.onnx.json",
    },
    "te": {
        "url": "https://github.com/rhasspy/piper/releases/download/v1.0.0/te_IN-google-medium.onnx",
        "config_url": "https://github.com/rhasspy/piper/releases/download/v1.0.0/te_IN-google-medium.onnx.json",
    },
    "mr": {
        "url": "https://github.com/rhasspy/piper/releases/download/v1.0.0/mr_IN-google-medium.onnx",
        "config_url": "https://github.com/rhasspy/piper/releases/download/v1.0.0/mr_IN-google-medium.onnx.json",
    },
    "kn": {
        "url": "https://github.com/rhasspy/piper/releases/download/v1.0.0/kn_IN-google-medium.onnx",
        "config_url": "https://github.com/rhasspy/piper/releases/download/v1.0.0/kn_IN-google-medium.onnx.json",
    },
    "gu": {
        "url": "https://github.com/rhasspy/piper/releases/download/v1.0.0/gu_IN-google-medium.onnx",
        "config_url": "https://github.com/rhasspy/piper/releases/download/v1.0.0/gu_IN-google-medium.onnx.json",
    },
}

def download_file(url, dest):
    if dest.exists():
        print(f"✓ {dest.name} already exists")
        return True
    print(f"Downloading {dest.name}...")
    try:
        resp = requests.get(url, stream=True, timeout=300)
        resp.raise_for_status()
        total = int(resp.headers.get("content-length", 0))
        with open(dest, "wb") as f, tqdm(total=total, unit="B", unit_scale=True) as pbar:
            for chunk in resp.iter_content(chunk_size=8192):
                f.write(chunk)
                pbar.update(len(chunk))
        return True
    except Exception as e:
        print(f"✗ Failed: {e}")
        return False

def main():
    print("Downloading Piper TTS models for 8 Indic languages + English...")
    success = 0
    for lang, urls in MODELS.items():
        onnx_path = TTS_DIR / f"{lang}.onnx"
        json_path = TTS_DIR / f"{lang}.onnx.json"
        if download_file(urls["url"], onnx_path):
            if download_file(urls["config_url"], json_path):
                success += 1
    print(f"\nDone: {success}/{len(MODELS)} models downloaded to {TTS_DIR}")
    if success < len(MODELS):
        print("Some models failed - check URLs at https://github.com/rhasspy/piper/releases")

if __name__ == "__main__":
    main()