# Multi-seed validation summary

Frozen encoders, 3 epochs, batch size 8; stratified validation split derived from labeled training data.
The best checkpoint per run was selected by validation macro-F1. Values below are mean ± sample standard deviation across seeds 42, 43, and 44.

| Model | Accuracy mean ± SD | Macro-F1 mean ± SD | Seed 42 | Seed 43 | Seed 44 |
|---|---:|---:|---:|---:|---:|
| Text only | 0.3994 ± 0.0281 | 0.3147 ± 0.0440 | 0.2806 | 0.3644 | 0.2993 |
| Image only | 0.3765 ± 0.0157 | 0.3665 ± 0.0088 | 0.3579 | 0.3661 | 0.3755 |
| Concatenation fusion | 0.3730 ± 0.0214 | 0.3689 ± 0.0191 | 0.3479 | 0.3852 | 0.3736 |
| Gated fusion | 0.3717 ± 0.0071 | 0.3698 ± 0.0045 | 0.3652 | 0.3742 | 0.3701 |

Test labels are unavailable; these are validation results only. Validation is a split from the labeled training CSV, not the organizer's official validation set.
