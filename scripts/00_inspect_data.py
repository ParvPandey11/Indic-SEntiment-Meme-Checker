"""Run first: shows columns, first rows and image counts for each split."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config
from src.data import find_csv, read_csv

for split in ["train", "test"]:
    try:
        df = read_csv(find_csv(split))
    except FileNotFoundError as e:
        print(e); continue
    print(f"\n=== {split}: {df.shape} ===")
    print(df.columns.tolist())
    print(df.head(3).to_string())
    d = config.IMG_DIRS[split]
    print("image folder:", d, "->", len(os.listdir(d)) if os.path.isdir(d) else "NOT FOUND")
