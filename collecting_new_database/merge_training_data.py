
import os
import sys
import argparse
import pandas as pd
import numpy as np

ROLES = ["Backend", "Frontend", "Mobile", "DevOps", "DataScientist"]


ID_COL         = "login"
GT_FLAG_COL    = "is_ground_truth"
BOOKKEEPING    = (ID_COL, GT_FLAG_COL)

TEXT_SUFFIXES = ("(desc.)", "(topic)")


def load_csv(path: str, id_prefix: str) -> pd.DataFrame:
    print(f"Loading {path} …")
    df = pd.read_csv(path, sep=";", low_memory=False)
    print(f"  Shape: {df.shape}")

    missing = [r for r in ROLES if r not in df.columns]
    if missing:
        sys.exit(f"[ERROR] Missing label columns in {path}: {missing}")


    if ID_COL not in df.columns:
        print(f"  [warn] no '{ID_COL}' column in {path} — synthesising '{id_prefix}_<row>' ids")
        df.insert(0, ID_COL, [f"{id_prefix}_{i:05d}" for i in range(len(df))])
    df[ID_COL] = df[ID_COL].astype(str)

    for r in ROLES:
        df[r] = pd.to_numeric(df[r], errors="coerce").fillna(0).astype(int)

    # Everything that is neither a label nor a bookkeeping column is a feature.
    feat_cols = [c for c in df.columns if c not in ROLES and c not in BOOKKEEPING]
    df[feat_cols] = df[feat_cols].apply(pd.to_numeric, errors="coerce").fillna(0)

    print(f"  Label distribution:")
    for r in ROLES:
        count = df[r].sum()
        pct   = count / len(df) * 100
        print(f"    {r:<16} {count:>5} ({pct:.1f}%)")

    return df


def _feature_richness(df: pd.DataFrame, suffix: str) -> float:
    cols = [c for c in df.columns if c.endswith(suffix)]
    if not cols:
        return 0.0
    X = df[cols].apply(pd.to_numeric, errors="coerce").fillna(0)
    return float((X > 0).sum(axis=1).mean())


def merge(
    old_path:       str,
    new_path:       str,
    output_path:    str,
    oversample_old: int,
    zero_text:      bool,
) -> None:

    df_old = load_csv(old_path, id_prefix="gt")
    df_new = load_csv(new_path, id_prefix="v4")

    old_feats = [c for c in df_old.columns if c not in ROLES and c not in BOOKKEEPING]
    new_feats = [c for c in df_new.columns if c not in ROLES and c not in BOOKKEEPING]

    only_in_old = set(old_feats) - set(new_feats)
    only_in_new = set(new_feats) - set(old_feats)
    in_both     = set(old_feats) & set(new_feats)

    print(f"\nFeature alignment:")
    print(f"  Old dataset : {len(old_feats)} features")
    print(f"  New dataset : {len(new_feats)} features")
    print(f"  Shared      : {len(in_both)}")
    print(f"  Only in old : {len(only_in_old)} — dropped (not in v4 vocab)")
    print(f"  Only in new : {len(only_in_new)} — filled with 0 for old rows")

    # ── Feature richness before zeroing ──────────────────────────
    old_desc_rich = _feature_richness(df_old, "(desc.)")
    new_desc_rich = _feature_richness(df_new, "(desc.)")
    print(f"\nText feature richness (avg non-zero desc per row):")
    print(f"  Old (GT):     {old_desc_rich:.1f}")
    print(f"  New (v4):     {new_desc_rich:.1f}")
    if old_desc_rich < 30:
        print(f"  ⚠  GT rows are sparse ({old_desc_rich:.1f} vs {new_desc_rich:.1f})")
        if zero_text:
            print(f"  → Zeroing (desc.) and (topic.) in GT rows to prevent distribution gap")
        else:
            print(f"  → --no-zero-text: keeping sparse text (may hurt text signal weight)")

    # ── Align old dataset to new feature space ────────────────────
    text_cols_zeroed = 0
    aligned_data = {}
    # Bookkeeping columns carried through verbatim
    aligned_data[ID_COL] = df_old[ID_COL].values
    for col in new_feats:
        is_text = any(col.endswith(s) for s in TEXT_SUFFIXES)
        if col in df_old.columns:
            if zero_text and is_text:
                aligned_data[col] = 0.0
                text_cols_zeroed += 1
            else:
                aligned_data[col] = df_old[col].values
        else:
            aligned_data[col] = 0.0
    for r in ROLES:
        aligned_data[r] = df_old[r].values

    df_old_aligned = pd.DataFrame(aligned_data, index=df_old.index)

    if zero_text:
        print(f"  Zeroed {text_cols_zeroed} text columns in GT rows")


    all_cols    = [ID_COL] + new_feats + ROLES
    df_new_full = df_new[all_cols].copy()
    old_aligned = df_old_aligned[all_cols]

    df_new_full[GT_FLAG_COL] = 0
    old_aligned = old_aligned.copy()
    old_aligned[GT_FLAG_COL] = 1

    if oversample_old != 1:
        print(f"\n[note] --oversample-old={oversample_old} ignored for the written file; "
              f"GT rows are written once and oversampled in-fold during training.")

    df_combined = pd.concat([df_new_full, old_aligned], ignore_index=True)

    print(f"\nRow counts:")
    print(f"  New (v4)             : {len(df_new):>6}  ({GT_FLAG_COL}=0)")
    print(f"  Old GT (×1)          : {len(df_old):>6}  ({GT_FLAG_COL}=1)")
    print(f"  Combined total       : {len(df_combined):>6}")

    # ── Label distribution after merge ───────────────────────────
    print(f"\nCombined label distribution:")
    for r in ROLES:
        count = df_combined[r].sum()
        pct   = count / len(df_combined) * 100
        bar   = "█" * (count // 40)
        print(f"  {r:<16} {count:>5} ({pct:.1f}%)  {bar}")

    multi = (df_combined[ROLES].sum(axis=1) > 1).sum()
    print(f"\n  Multi-label rows : {multi} ({multi/len(df_combined)*100:.1f}%)")
    print(f"  Feature columns  : {len(new_feats)}")

    # ── Write output ──────────────────────────────────────────────
    print(f"\nWriting {output_path} …")
    df_combined.to_csv(output_path, sep=";", index=False)
    print(f"  Done. {len(df_combined)} rows × {len(df_combined.columns)} columns")

    print(f"\nNext step:")
    print(f"  python train_model.py \\")
    print(f"    --algo lgbm \\")
    print(f"    --data {output_path} \\")
    print(f"    --output models/technical_roles_model_v5.pkl")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Merge ground truth with v4 training data for v5 retraining."
    )
    parser.add_argument(
        "--old", type=str, default="processed_ground_truth.csv",
        help="Ground truth CSV (default: processed_ground_truth.csv)"
    )
    parser.add_argument(
        "--new", type=str, default="training_data.csv",
        help="v4 training CSV (default: training_data.csv)"
    )
    parser.add_argument(
        "--output", type=str, default="training_data_combined.csv",
        help="Output combined CSV (default: training_data_combined.csv)"
    )
    parser.add_argument(
        "--oversample-old", type=int, default=1,
        help="Deprecated / no-op for the written file. GT rows are always "
             "written once; oversampling now happens in-fold during training."
    )
    parser.add_argument(
        "--no-zero-text", dest="zero_text", action="store_false",
        help="Keep sparse GT text features (not recommended — creates distribution gap)"
    )
    parser.set_defaults(zero_text=True)
    args = parser.parse_args()

    merge(
        old_path=args.old,
        new_path=args.new,
        output_path=args.output,
        oversample_old=args.oversample_old,
        zero_text=args.zero_text,
    )