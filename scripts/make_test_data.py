"""Download sample photos and build the files used to test the app.

Creates, under sample_data/ (git-ignored):
  images/          N photos from picsum.photos (real Unsplash photos, several sizes)
  single/          a few images for Single mode, plus broken.jpg (random bytes)
  bulk_small.zip   10 images: quick functional check
  bulk_large.zip   all N images (some re-encoded as PNG/WebP): load for the dashboard video
  edge_cases.zip   valid images mixed with junk the app must skip or survive
  not_a_zip.zip    a text file with a .zip extension (exercises the BadZipFile path)

Usage:  python scripts/make_test_data.py --count 120
"""

from __future__ import annotations

import argparse
import io
import os
import shutil
import sys
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from PIL import Image

SIZES = [(640, 480), (800, 600), (1024, 768), (1280, 853), (480, 640), (1600, 1067)]
OUT = Path(__file__).resolve().parents[1] / "sample_data"


def download(index: int, out_dir: Path) -> Path | None:
    width, height = SIZES[index % len(SIZES)]
    url = f"https://picsum.photos/seed/da3408-{index}/{width}/{height}"
    path = out_dir / f"photo_{index:03d}.jpg"
    if path.exists() and path.stat().st_size > 0:
        return path
    request = urllib.request.Request(url, headers={"User-Agent": "da3408-a4-test-data/1.0"})
    error: Exception | None = None
    for _ in range(3):
        try:
            with urllib.request.urlopen(request, timeout=30) as response:
                data = response.read()
            Image.open(io.BytesIO(data)).verify()
            path.write_bytes(data)
            return path
        except Exception as exc:
            error = exc
    print(f"  ! could not download {url}: {error}", file=sys.stderr)
    return None


def encoded(path: Path, fmt: str) -> bytes:
    buffer = io.BytesIO()
    Image.open(path).convert("RGB").save(buffer, format=fmt)
    return buffer.getvalue()


def png_bytes(image: Image.Image) -> bytes:
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--count", type=int, default=120, help="number of photos to download (default 120)")
    args = parser.parse_args()

    images_dir = OUT / "images"
    single_dir = OUT / "single"
    images_dir.mkdir(parents=True, exist_ok=True)
    single_dir.mkdir(parents=True, exist_ok=True)

    print(f"Downloading {args.count} photos into {images_dir} …")
    with ThreadPoolExecutor(max_workers=8) as pool:
        photos = [p for p in pool.map(lambda i: download(i, images_dir), range(args.count)) if p]
    if len(photos) < 10:
        sys.exit("Fewer than 10 photos downloaded; check your internet connection and retry.")
    print(f"  got {len(photos)} photos")

    for photo in photos[:3]:
        shutil.copy(photo, single_dir / photo.name)
    (single_dir / "broken.jpg").write_bytes(os.urandom(4096))

    with zipfile.ZipFile(OUT / "bulk_small.zip", "w", zipfile.ZIP_DEFLATED) as zf:
        for photo in photos[:10]:
            zf.write(photo, f"bulk_small/{photo.name}")

    with zipfile.ZipFile(OUT / "bulk_large.zip", "w", zipfile.ZIP_DEFLATED) as zf:
        for i, photo in enumerate(photos):
            if i % 10 == 5:
                zf.writestr(f"bulk_large/{photo.stem}.png", encoded(photo, "PNG"))
            elif i % 15 == 7:
                zf.writestr(f"bulk_large/{photo.stem}.webp", encoded(photo, "WEBP"))
            else:
                zf.write(photo, f"bulk_large/{photo.name}")

    print("Building edge_cases.zip (this renders two very large test images, give it a few seconds) …")
    real_jpeg = photos[0].read_bytes()
    gradient = Image.linear_gradient("L").resize((8000, 4000)).convert("RGB")  # 32 MP, small as PNG
    bomb = Image.new("1", (12000, 12000))  # 144 MP: above Pillow's decompression-bomb limit
    with zipfile.ZipFile(OUT / "edge_cases.zip", "w", zipfile.ZIP_DEFLATED) as zf:
        zf.write(photos[1], "edge_cases/normal_1.jpg")
        zf.write(photos[2], "edge_cases/normal_2.jpg")
        zf.writestr("edge_cases/as_png.png", encoded(photos[3], "PNG"))
        zf.writestr("edge_cases/as_webp.webp", encoded(photos[4], "WEBP"))
        zf.write(photos[5], "edge_cases/holiday/beach/IMG_0001.JPG")  # nested folder, upper-case extension
        zf.writestr("edge_cases/huge_panorama_32MP.png", png_bytes(gradient))
        zf.writestr("edge_cases/decompression_bomb_144MP.png", png_bytes(bomb))
        zf.writestr("edge_cases/corrupt.jpg", os.urandom(8192))
        zf.writestr("edge_cases/truncated.jpg", real_jpeg[:2048])
        zf.writestr("edge_cases/empty.png", b"")
        zf.writestr("edge_cases/README.txt", "This is not an image.\n")
        zf.writestr("edge_cases/data.csv", "a,b\n1,2\n")
        zf.writestr("edge_cases/.DS_Store", b"\x00" * 64)
        zf.writestr("__MACOSX/edge_cases/._normal_1.jpg", b"\x00" * 64)

    (OUT / "not_a_zip.zip").write_text("I am a text file pretending to be a ZIP.\n")

    print("\nCreated:")
    for path in sorted(OUT.glob("*.zip")):
        print(f"  {path.relative_to(OUT.parent)}  ({path.stat().st_size / 1e6:.1f} MB)")
    print(f"  {single_dir.relative_to(OUT.parent)}/  ({len(list(single_dir.iterdir()))} files)")


if __name__ == "__main__":
    main()
