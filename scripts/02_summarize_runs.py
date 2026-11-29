"""Summarize validation metrics for the recorded three-seed baselines."""
import json
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config


RUNS = {
    "Text only": ["text_frozen_e3", "text_frozen_e3_s43", "text_frozen_e3_s44"],
    "Image only": ["image_frozen_e3", "image_frozen_e3_s43", "image_frozen_e3_s44"],
    "Concatenation fusion": ["fusion_frozen_e3", "fusion_concat_frozen_e3_s43", "fusion_concat_frozen_e3_s44"],
    "Gated fusion": ["fusion_gated_frozen_e3", "fusion_gated_frozen_e3_s43", "fusion_gated_frozen_e3_s44"],
}


def main():
    details = {}
    for model, names in RUNS.items():
        details[model] = []
        for name in names:
            path = Path(config.RUNS_DIR) / name / "metrics.json"
            if not path.is_file():
                raise FileNotFoundError(f"Missing metrics file: {path}")
            payload = json.loads(path.read_text(encoding="utf-8"))
            details[model].append({
                "seed": payload["args"]["seed"],
                "accuracy": payload["val"]["accuracy"],
                "macro_f1": payload["val"]["macro_f1"],
            })

    report = [
        "# Multi-seed validation summary",
        "",
        "Frozen encoders, 3 epochs, batch size 8; stratified validation split derived from labeled training data.",
        "The best checkpoint per run was selected by validation macro-F1. Values below are mean ± sample standard deviation across seeds 42, 43, and 44.",
        "",
        "| Model | Accuracy mean ± SD | Macro-F1 mean ± SD | Seed 42 | Seed 43 | Seed 44 |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for model, rows in details.items():
        acc = [r["accuracy"] for r in rows]
        f1 = [r["macro_f1"] for r in rows]
        seeds = {r["seed"]: r["macro_f1"] for r in rows}
        report.append(
            f"| {model} | {statistics.mean(acc):.4f} ± {statistics.stdev(acc):.4f} "
            f"| {statistics.mean(f1):.4f} ± {statistics.stdev(f1):.4f} "
            f"| {seeds[42]:.4f} | {seeds[43]:.4f} | {seeds[44]:.4f} |"
        )
    report += [
        "",
        "Test labels are unavailable; these are validation results only. Validation is a split from the labeled training CSV, not the organizer's official validation set.",
        "",
    ]
    out = Path(config.ROOT) / "reports" / "multiseed_validation.md"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(report), encoding="utf-8")
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
