"""Download preprocessed ETH/UCY trajectory CSV files."""

from __future__ import annotations

import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.ethucy import DATA_DIR, ETHUCY_FILES


def download_file(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists():
        print(f"  已存在，跳过: {dest.name}")
        return
    print(f"  下载: {dest.name}")
    urllib.request.urlretrieve(url, dest)


def main() -> None:
    print(f"数据保存目录: {DATA_DIR}")
    for name, url in ETHUCY_FILES.items():
        dest = DATA_DIR / f"Final_data_{name}.csv"
        download_file(url, dest)
    print("ETH/UCY 数据下载完成。")


if __name__ == "__main__":
    main()
