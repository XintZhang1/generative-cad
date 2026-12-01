"""Fetch the official Fusion 360 Gallery reconstruction archive in resumable ranges."""

from concurrent.futures import ThreadPoolExecutor
import argparse
from pathlib import Path
import shutil
import tarfile
import time
import zipfile
import requests


PUBLIC = Path(__file__).resolve().parent / "data" / "public"
FUSION_URL = "https://fusion-360-gallery-dataset.s3-us-west-2.amazonaws.com/reconstruction/r1.0.1/r1.0.1.zip"
FUSION = PUBLIC / "fusion-reconstruction-r1.0.1.zip"
DEEPCAD_URL = "https://www.cs.columbia.edu/cg/deepcad/data.tar"


def fetch():
    PUBLIC.mkdir(parents=True, exist_ok=True)
    if FUSION.is_file() and zipfile.is_zipfile(FUSION):
        return FUSION
    parts = PUBLIC / "fusion-ranges"
    parts.mkdir(exist_ok=True)
    with requests.get(FUSION_URL, headers={"Range": "bytes=0-0"}, stream=True, timeout=40) as r:
        r.raise_for_status()
        total = int(r.headers["Content-Range"].split("/")[-1])
    size = 8 * 1024 * 1024
    count = (total + size - 1) // size

    def piece(i):
        path = parts / f"{i:04}.bin"
        first, end = size * i, min(total, size * (i + 1)) - 1
        expected = end - first + 1
        if path.is_file() and path.stat().st_size == expected:
            return path
        tmp = path.with_suffix(".part")
        for attempt in range(4):
            try:
                with requests.get(
                    FUSION_URL, headers={"Range": f"bytes={first}-{end}"}, stream=True, timeout=(12, 60)
                ) as r:
                    r.raise_for_status()
                    if r.headers.get("Content-Range") != f"bytes {first}-{end}/{total}":
                        raise IOError("Unexpected archive range.")
                    with tmp.open("wb") as out:
                        for chunk in r.iter_content(512 * 1024):
                            out.write(chunk)
                if tmp.stat().st_size != expected:
                    raise IOError("Incomplete archive range.")
                tmp.replace(path)
                return path
            except (requests.RequestException, OSError):
                if attempt == 3:
                    raise
                time.sleep(1 + attempt)

    with ThreadPoolExecutor(max_workers=12) as pool:
        paths = []
        for i, path in enumerate(pool.map(piece, range(count))):
            paths.append(path)
            if (i + 1) % 25 == 0:
                print(f"Fusion archive {i + 1}/{count} ranges", flush=True)
    joined = FUSION.with_suffix(".part")
    with joined.open("wb") as out:
        for path in paths:
            with path.open("rb") as src:
                shutil.copyfileobj(src, out, 1024 * 1024)
    with zipfile.ZipFile(joined) as z:
        assert "r1.0.1/train_test.json" in z.namelist()
    joined.replace(FUSION)
    for path in paths:
        path.unlink()
    parts.rmdir()
    return FUSION


def fetch_deepcad():
    PUBLIC.mkdir(parents=True, exist_ok=True)
    path = PUBLIC / "deepcad.tar.gz"
    if path.is_file():
        with tarfile.open(path, "r:gz") as tar:
            tar.getmember("data/cad_json.tar.gz")
        return path
    tmp = path.with_suffix(".part")
    with requests.get(DEEPCAD_URL, stream=True, timeout=(15, 90)) as r:
        r.raise_for_status()
        with tmp.open("wb") as out:
            for chunk in r.iter_content(1024 * 1024):
                out.write(chunk)
    with tarfile.open(tmp, "r:gz") as tar:
        tar.getmember("data/train_val_test_split.json")
    tmp.replace(path)
    return path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=["fusion", "deepcad", "all"], default="fusion")
    args = parser.parse_args()
    if args.dataset in ("fusion", "all"):
        print(fetch())
    if args.dataset in ("deepcad", "all"):
        print(fetch_deepcad())
