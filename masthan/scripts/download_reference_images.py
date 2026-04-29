from __future__ import annotations

from io import BytesIO
from pathlib import Path

import requests
from PIL import Image

IMAGE_URLS = {
    "ncbi_annotation_process": "https://cdn.ncbi.nlm.nih.gov/pmc/blobs/9699/3951655/eb7906eb97d1/nihms557856f1.gif",
    "ncbi_normalization_example": "https://cdn.ncbi.nlm.nih.gov/pmc/blobs/9699/3951655/47315239869d/nihms557856f2.gif",
}


def download_and_convert(name: str, url: str, raw_dir: Path, fig_dir: Path) -> None:
    response = requests.get(url, timeout=30)
    response.raise_for_status()

    raw_path = raw_dir / f"{name}.gif"
    raw_path.write_bytes(response.content)

    with Image.open(BytesIO(response.content)) as img:
        rgb = img.convert("RGB")
        out_path = fig_dir / f"{name}.png"
        rgb.save(out_path, format="PNG")


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    raw_dir = root / "data" / "reference_images"
    fig_dir = root / "report" / "figures"
    raw_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    for name, url in IMAGE_URLS.items():
        try:
            download_and_convert(name, url, raw_dir, fig_dir)
            print(f"Downloaded {name}")
        except Exception as exc:
            print(f"Failed {name}: {exc}")
