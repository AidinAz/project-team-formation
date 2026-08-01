

import os
import sys
import json
import random
import argparse

import pandas as pd
import numpy as np


# ── Thresholds ────────────────────────────────────────────────────────────────

# A well-extracted profile (with READMEs + commit messages) should have at
# least this many non-zero (desc.) features on average.
# Profiles built WITHOUT readme/commit text typically average < 20.
README_ENRICHED_THRESHOLD = 40   # non-zero (desc.) features per profile
COMMIT_ENRICHED_THRESHOLD = 5    # extra non-zero features from commit text alone


def _load_sample(features_dir: str, n: int) -> list[dict]:
    """Load a random sample of feature JSONs from the features directory."""
    all_files = [
        f for f in os.listdir(features_dir)
        if f.endswith("_features.json")
    ]
    if not all_files:
        sys.exit(f"[ERROR] No *_features.json files found in {features_dir}")

    sample = random.sample(all_files, min(n, len(all_files)))
    profiles = []
    for fname in sample:
        try:
            with open(os.path.join(features_dir, fname)) as f:
                profiles.append(json.load(f))
        except Exception:
            pass
    return profiles


def _feature_stats(profiles: list[dict]) -> dict:
    """Compute per-profile feature counts for each suffix type."""
    stats = {
        "desc_nonzero":  [],
        "topic_nonzero": [],
        "dep_nonzero":   [],
        "total_nonzero": [],
    }
    for p in profiles:
        desc  = sum(1 for k in p if k.endswith("(desc.)")  and float(p[k] or 0) > 0)
        topic = sum(1 for k in p if k.endswith("(topic)")  and float(p[k] or 0) > 0)
        dep   = sum(1 for k in p if k.endswith("(dep.)")   and float(p[k] or 0) > 0)
        total = sum(1 for v in p.values() if float(v or 0) > 0)
        stats["desc_nonzero"].append(desc)
        stats["topic_nonzero"].append(topic)
        stats["dep_nonzero"].append(dep)
        stats["total_nonzero"].append(total)
    return {k: np.mean(v) for k, v in stats.items()}


def _csv_stats(path: str) -> dict | None:
    """Compute feature richness stats from the training CSV."""
    if not os.path.exists(path):
        return None
    try:
        df = pd.read_csv(path, sep=";", low_memory=False)
    except Exception as e:
        print(f"  [warn] Could not read {path}: {e}")
        return None

    desc_cols  = [c for c in df.columns if c.endswith("(desc.)")]
    topic_cols = [c for c in df.columns if c.endswith("(topic)")]
    dep_cols   = [c for c in df.columns if c.endswith("(dep.)")]

    X = df[desc_cols + topic_cols + dep_cols].apply(pd.to_numeric, errors="coerce").fillna(0)

    return {
        "rows":           len(df),
        "desc_nonzero":   (X[desc_cols]  > 0).sum(1).mean(),
        "topic_nonzero":  (X[topic_cols] > 0).sum(1).mean(),
        "dep_nonzero":    (X[dep_cols]   > 0).sum(1).mean(),
    }


def _verdict(json_stats: dict, csv_stats: dict | None) -> tuple[str, list[str]]:
    """
    Return (verdict_label, list_of_recommendations).
    verdict_label: "OK" | "STALE" | "PARTIAL"
    """
    avg_desc  = json_stats["desc_nonzero"]
    avg_topic = json_stats["topic_nonzero"]

    recs = []

    if avg_desc >= README_ENRICHED_THRESHOLD:
        verdict = "OK"
    elif avg_desc >= 20:
        verdict = "PARTIAL"
        recs.append(
            f"  Feature JSONs have moderate text richness (avg {avg_desc:.1f} desc features).\n"
            "  They may have been built without commit message enrichment.\n"
            "  Consider re-extracting for best results."
        )
    else:
        verdict = "STALE"
        recs.append(
            f"  Feature JSONs are SPARSE (avg {avg_desc:.1f} desc features, expected ≥{README_ENRICHED_THRESHOLD}).\n"
            "  They were almost certainly built before README/commit enrichment was added.\n"
            "  The model trains on sparse text but predicts on rich text — this gap\n"
            "  inflates desc/topic signals at inference without a matching training signal."
        )

    # Check CSV vs JSON gap
    if csv_stats:
        csv_desc = csv_stats.get("desc_nonzero", 0)
        json_desc = avg_desc
        gap = abs(csv_desc - json_desc)
        if gap > 15:
            recs.append(
                f"\n  WARNING: The training CSV has {csv_desc:.1f} mean non-zero desc features\n"
                f"  but the feature JSONs have {json_desc:.1f}. This suggests the CSV was\n"
                f"  built from a different (older) set of feature JSONs."
            )

    if verdict != "OK":
        recs.append(
            "\n  HOW TO FIX\n"
            "  ----------\n"
            "  1. Delete (or rename) output_features/_progress.txt  — forces full re-extraction\n"
            "  2. Re-run:  python extract_features_batch.py\n"
            "     This uses the current pipeline which includes README + commit text.\n"
            "  3. Re-run:  python build_training_dataset.py\n"
            "  4. Re-run:  python merge_training_data.py  (if using combined dataset)\n"
            "  5. Re-run:  python train_model.py\n"
            "\n"
            "  To force re-extraction of a specific login only:\n"
            "     grep -v '^username$' output_features/_progress.txt > /tmp/p.txt\n"
            "     mv /tmp/p.txt output_features/_progress.txt\n"
            "     python extract_features_batch.py"
        )

    return verdict, recs


def diagnose(features_dir: str, training_csv: str, sample: int) -> None:
    print("=" * 62)
    print("TRAINING / INFERENCE DISTRIBUTION GAP DIAGNOSTICS")
    print("=" * 62)

    # ── Step 1: Feature JSON analysis ────────────────────────────────
    print(f"\n[1] Sampling {sample} feature JSONs from {features_dir} …")
    all_files = [f for f in os.listdir(features_dir) if f.endswith("_features.json")]
    if not all_files:
        print(f"  [ERROR] No feature JSONs found in {features_dir}")
        print("  Run extract_features_batch.py first to generate them.")
        return

    print(f"  Found {len(all_files)} feature JSONs — sampling {min(sample, len(all_files))}")
    profiles = _load_sample(features_dir, sample)
    if not profiles:
        print("  [ERROR] Could not load any profiles.")
        return

    jstats = _feature_stats(profiles)

    print(f"\n  Feature richness (avg per profile, n={len(profiles)}):")
    print(f"    (desc.)  non-zero : {jstats['desc_nonzero']:6.1f}  "
          f"[expected ≥{README_ENRICHED_THRESHOLD} if README-enriched]")
    print(f"    (topic)  non-zero : {jstats['topic_nonzero']:6.1f}")
    print(f"    (dep.)   non-zero : {jstats['dep_nonzero']:6.1f}")
    print(f"    total    non-zero : {jstats['total_nonzero']:6.1f}")

    # ── Step 2: Training CSV analysis ─────────────────────────────────
    csv_stats = None
    if os.path.exists(training_csv):
        print(f"\n[2] Analysing training CSV: {training_csv} …")
        csv_stats = _csv_stats(training_csv)
        if csv_stats:
            print(f"  Rows: {csv_stats['rows']}")
            print(f"  Mean non-zero (desc.)  per row: {csv_stats['desc_nonzero']:.1f}")
            print(f"  Mean non-zero (topic)  per row: {csv_stats['topic_nonzero']:.1f}")
            print(f"  Mean non-zero (dep.)   per row: {csv_stats['dep_nonzero']:.1f}")
    else:
        print(f"\n[2] Training CSV not found: {training_csv} — skipping CSV analysis")

    # ── Step 3: Verdict ───────────────────────────────────────────────
    verdict, recs = _verdict(jstats, csv_stats)
    print("\n" + "=" * 62)

    if verdict == "OK":
        print("VERDICT: ✓  Feature JSONs appear README/commit-enriched.")
        print(f"  Average {jstats['desc_nonzero']:.1f} non-zero (desc.) features/profile")
        print("  — consistent with README + commit text enrichment.")
        print("  No action needed.")
    elif verdict == "PARTIAL":
        print("VERDICT: ⚠  Feature JSONs may be partially enriched.")
        for r in recs:
            print(r)
    else:
        print("VERDICT: ✗  Feature JSONs are STALE — README/commit gap detected.")
        for r in recs:
            print(r)

    print("=" * 62)

    # ── Step 4: Per-role distribution gap hint ────────────────────────
    if csv_stats and csv_stats["desc_nonzero"] < 20:
        print()
        print("ADDITIONAL NOTE: The training CSV has very sparse text features.")
        print(f"  Avg {csv_stats['desc_nonzero']:.1f} non-zero (desc.) per row.")
        print("  This is typical of processed_ground_truth_1.csv (SO-derived labels),")
        print("  which was built before README enrichment was added.")
        print()
        print("  If you are using merge_training_data.py (combining old GT with new data),")
        print("  the merged dataset mixes old (sparse) and new (rich) rows. At inference,")
        print("  ALL developers get rich features. This bimodal training distribution")
        print("  causes the model to under-weight text signals.")
        print()
        print("  RECOMMENDED: regenerate processed_ground_truth_1.csv features by")
        print("  re-running extract_features_batch.py on those logins, OR rely solely")
        print("  on training_data.csv (new data only, already README-enriched) and")
        print("  skip merge_training_data.py.")


# ── CLI ───────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Detect training/inference distribution gap from README/commit enrichment."
    )
    parser.add_argument(
        "--features-dir", type=str, default="output_features",
        help="Directory containing *_features.json files (default: output_features)"
    )
    parser.add_argument(
        "--training-csv", type=str, default="training_data.csv",
        help="Training CSV to compare against (default: training_data.csv)"
    )
    parser.add_argument(
        "--sample", type=int, default=200,
        help="Number of feature JSONs to sample (default: 200)"
    )
    args = parser.parse_args()

    diagnose(
        features_dir=args.features_dir,
        training_csv=args.training_csv,
        sample=args.sample,
    )