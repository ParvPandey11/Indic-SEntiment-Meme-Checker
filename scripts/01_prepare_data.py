"""Builds data/processed/{train,val,test}.csv with image_path, text, label, label_name."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config
from src.data import build_split
from sklearn.model_selection import train_test_split

os.makedirs(config.PROCESSED_DIR, exist_ok=True)
all_train = build_split("train")
labeled = all_train[all_train.label >= 0].copy()
if labeled.empty or labeled.label.nunique() < 2:
    raise ValueError("train.csv needs labeled examples from at least two sentiment classes")
train, val = train_test_split(
    labeled, test_size=0.15, random_state=config.SEED, stratify=labeled.label,
)
test = build_split("test")

for split, df in (("train", train), ("val", val), ("test", test)):
    df.to_csv(os.path.join(config.PROCESSED_DIR, f"{split}.csv"), index=False, encoding="utf-8")
    print(f"saved {split}: {len(df)} rows")
    print(df.label_name.value_counts(dropna=False).to_string(), "\n")

print("Created val.csv from a stratified 15% of train.csv; source CSVs and test data were left unchanged.")
