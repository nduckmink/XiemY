"""Download Polyvore datasets from Kaggle (for running EXP-004 outside Kaggle, e.g. on Colab).

Needs Kaggle API credentials: ~/.kaggle/kaggle.json, or KAGGLE_USERNAME + KAGGLE_KEY, or
KAGGLE_API_TOKEN in the environment.

Example:
    python scripts/fetch_polyvore_kaggle.py --out /content/data
    python scripts/fetch_polyvore_kaggle.py --out /content/data --refs owner/slug owner2/slug2

Without --refs it searches Kaggle for "polyvore" and takes the dataset titled "Polyvore-Images"
plus the largest dataset titled "polyvore" (the ones the EXP-004 notebook uses on Kaggle).
"""

from __future__ import annotations

import argparse
import io
import re
import subprocess
import sys
from pathlib import Path

import pandas as pd

_UNITS = {"B": 1, "KB": 1e3, "MB": 1e6, "GB": 1e9, "TB": 1e12}


def parse_size(s) -> float:
    if isinstance(s, (int, float)):
        return float(s)
    m = re.match(r"\s*([\d.]+)\s*([KMGT]?B)", str(s).upper())
    return float(m.group(1)) * _UNITS[m.group(2)] if m else 0.0


def parse_listing(text: str) -> pd.DataFrame:
    """CSV from `kaggle datasets list --csv`. Newer kaggle versions print warnings (e.g.
    "Looks like you're using an outdated kaggle version") before the header, so skip to it."""
    lines = text.splitlines()
    start = next((i for i, line in enumerate(lines) if line.lower().startswith("ref,")), None)
    if start is None:
        raise SystemExit(f"Unexpected output from kaggle datasets list:\n{text[:2000]}")
    df = pd.read_csv(io.StringIO("\n".join(lines[start:])))
    df.columns = [c.strip() for c in df.columns]
    return df


def pick_refs(listing: pd.DataFrame) -> list[str]:
    """From `kaggle datasets list -s polyvore --csv` output, pick the image datasets."""
    size_col = next((c for c in ("size", "totalBytes", "total_bytes") if c in listing), None)
    sizes = listing[size_col].map(parse_size) if size_col else 0.0
    titles = listing["title"] if "title" in listing else listing["ref"].str.split("/").str[-1]
    df = listing.assign(_title=titles.astype(str).str.strip().str.lower(), _bytes=sizes)
    refs = []
    images = df[df["_title"] == "polyvore-images"].sort_values("_bytes", ascending=False)
    if len(images):
        refs.append(images["ref"].iloc[0])
    plain = df[df["_title"] == "polyvore"].sort_values("_bytes", ascending=False)
    if len(plain) and (size_col is None or plain["_bytes"].iloc[0] > 100e6):  # skip tiny copies
        refs.append(plain["ref"].iloc[0])
    return refs


def kaggle(*args: str) -> str:
    r = subprocess.run(["kaggle", *args], capture_output=True, text=True, check=False)
    if r.returncode != 0:
        sys.exit(f"kaggle {' '.join(args)} failed (check the Kaggle API key):\n{r.stdout}\n{r.stderr}")
    return r.stdout


TITLE_FILES = ("polyvore_outfit_titles.json", "polyvore_outfits/polyvore_outfit_titles.json",
               "polyvore-outfits/polyvore_outfit_titles.json")


# Public mirror of the Polyvore Outfits release (Vasileva et al. 2018) that keeps the titles file.
TITLES_URL = ("https://huggingface.co/datasets/Stylique/Polyvore/resolve/main/"
              "polyvore_outfit_titles.json")


def fetch_titles_url(out: Path, url: str = TITLES_URL) -> Path | None:
    import urllib.request

    out.mkdir(parents=True, exist_ok=True)
    dest = out / "polyvore_outfit_titles.json"
    try:
        urllib.request.urlretrieve(url, dest)
    except OSError as e:
        print(f"Could not download {url}: {e}")
        return None
    print(f"Outfit titles: {dest} (from {url})")
    return dest


def fetch_titles(refs: list[str], out: Path) -> Path | None:
    """Download only the outfit titles file (a few MB) instead of the whole dataset."""
    import zipfile

    out.mkdir(parents=True, exist_ok=True)
    hit = fetch_titles_url(out)
    if hit is not None:
        return hit
    for ref in refs:
        for name in TITLE_FILES:
            r = subprocess.run(["kaggle", "datasets", "download", ref, "-f", name, "-p", str(out),
                                "--force"], capture_output=True, text=True, check=False)
            if r.returncode != 0:
                continue
            for z in out.glob("*.zip"):
                with zipfile.ZipFile(z) as f:
                    f.extractall(out)
                z.unlink()
            hits = sorted(out.rglob("*outfit_titles*.json"))
            if hits:
                print(f"Outfit titles: {hits[0]} (from {ref})")
                return hits[0]
    print("No outfit titles file found in", ", ".join(refs))
    return None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/raw/polyvore")
    ap.add_argument("--refs", nargs="*", help="Kaggle dataset refs (owner/slug); default: search")
    ap.add_argument("--titles-only", action="store_true",
                    help="only download polyvore_outfit_titles.json (for EXP-008)")
    args = ap.parse_args()

    refs = args.refs
    if args.titles_only and not refs and fetch_titles_url(Path(args.out)) is not None:
        return
    if not refs:
        listing = parse_listing(kaggle("datasets", "list", "-s", "polyvore", "--csv"))
        print(listing.to_string(index=False))
        refs = pick_refs(listing)
    if not refs:
        sys.exit("No Polyvore image dataset found on Kaggle; pass --refs owner/slug")
    out = Path(args.out)
    if args.titles_only:
        fetch_titles(refs, out)
        return
    for ref in refs:
        dest = out / ref.replace("/", "__")
        if dest.exists() and any(dest.iterdir()):
            print(f"Already downloaded: {ref} -> {dest}")
            continue
        dest.mkdir(parents=True, exist_ok=True)
        print(f"Downloading {ref} -> {dest} (can take several minutes)", flush=True)
        subprocess.run(["kaggle", "datasets", "download", ref, "-p", str(dest), "--unzip"],
                       check=True)
    print("Done:", ", ".join(refs))


if __name__ == "__main__":
    main()
