"""Download and extract Imagenette (about 330 MB) into data/.

    python scripts/setup_data.py

The dataset is not committed to git; this script recreates it.
Imagenette: https://github.com/fastai/imagenette (Apache-2.0 licence).
"""
from __future__ import annotations

import argparse
import hashlib
import sys
import tarfile
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import ROOT, load_config  # noqa: E402


def download(url: str, dest: Path) -> None:
    tmp = dest.with_suffix(".part")
    with urllib.request.urlopen(url) as resp, open(tmp, "wb") as f:
        total = int(resp.headers.get("Content-Length", 0))
        done, next_report = 0, 10
        while chunk := resp.read(1 << 20):
            f.write(chunk)
            done += len(chunk)
            if total and 100 * done / total >= next_report:
                mb_done, mb_total = done / 2**20, total / 2**20
                print(f"  {next_report}%  ({mb_done:.0f} / {mb_total:.0f} MB)", flush=True)
                next_report += 10
    tmp.replace(dest)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", default="configs/default.yaml")
    args = ap.parse_args()
    ds = load_config(ROOT / args.config)["dataset"]

    data_dir = ROOT / load_config(ROOT / args.config)["paths"]["data_dir"]
    target = data_dir / ds["name"]
    if (target / "val").is_dir() and (target / "train").is_dir():
        print(f"Dataset already present in {target.relative_to(ROOT).as_posix()}/")
        return

    data_dir.mkdir(parents=True, exist_ok=True)
    archive = data_dir / Path(ds["url"]).name
    if not archive.exists():
        print(f"Downloading {ds['url']}")
        download(ds["url"], archive)

    sha = hashlib.sha256()
    with open(archive, "rb") as f:
        while chunk := f.read(1 << 20):
            sha.update(chunk)
    print(f"Archive SHA-256: {sha.hexdigest()}")

    print("Extracting ...")
    with tarfile.open(archive) as tar:
        tar.extractall(data_dir, filter="data")  # "data" filter blocks unsafe paths
    archive.unlink()
    n_val = sum(1 for _ in (target / "val").rglob("*.JPEG"))
    n_train = sum(1 for _ in (target / "train").rglob("*.JPEG"))
    print(f"Done: {n_train} training and {n_val} validation images.")


if __name__ == "__main__":
    main()
