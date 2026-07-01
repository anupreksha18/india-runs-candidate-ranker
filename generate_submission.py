"""
Step 4: Generate final submission CSV from top100.json.

Reads top100.json produced by rank_candidates.py and writes a
properly formatted submission.csv that passes validate_submission.py.

Format required:
  candidate_id, rank, score, reasoning
  - Exactly 100 rows
  - score must be non-increasing (rank 1 = highest score)
  - candidate_id format: CAND_XXXXXXX (7 digits)
  - reasoning: short text string per candidate
"""

import csv
import json
import os
import sys

# ── paths ──────────────────────────────────────────────────────────────────
BASE_DIR   = os.path.dirname(os.path.abspath(__file__))
INPUT      = os.path.join(BASE_DIR, "top100.json")
OUTPUT     = os.path.join(BASE_DIR, "submission.csv")


def build_reasoning(candidate):
    """
    Build a concise reasoning string from candidate data.
    Uses the pre-built reason field from rank_candidates.py.
    Strips commas so CSV stays clean, truncates to 300 chars.
    """
    reason = candidate.get("reason", "")
    # Remove commas to avoid breaking CSV columns
    reason = reason.replace(",", ";")
    # Truncate to keep CSV manageable
    if len(reason) > 300:
        reason = reason[:297] + "..."
    return reason


def normalize_scores(candidates):
    """
    Scale final_score to a clean 0.99 → 0.01 range.
    Rank 1 = highest score (0.99), rank 100 = lowest (0.01).
    """
    scores = [c["final_score"] for c in candidates]
    max_s  = max(scores)
    min_s  = min(scores)
    rng    = max_s - min_s if max_s != min_s else 1.0

    normalized = []
    for c in candidates:
        # Higher final_score → closer to 0.99
        scaled = 0.01 + ((c["final_score"] - min_s) / rng) * 0.98
        normalized.append(round(scaled, 4))

    # Ensure strictly non-increasing (rank 1 first = highest)
    # candidates are already sorted by rank ascending
    for i in range(1, len(normalized)):
        if normalized[i] >= normalized[i - 1]:
            normalized[i] = round(normalized[i - 1] - 0.0001, 4)

    return normalized


if __name__ == "__main__":
    # Load top100.json
    if not os.path.exists(INPUT):
        print(f"ERROR: {INPUT} not found.")
        print("Run rank_candidates.py first.")
        sys.exit(1)

    with open(INPUT, "r", encoding="utf-8") as f:
        candidates = json.load(f)

    if len(candidates) != 100:
        print(f"ERROR: expected 100 candidates in top100.json, got {len(candidates)}")
        sys.exit(1)

    # Sort by rank to be safe
    candidates.sort(key=lambda c: c["rank"])

    # Normalize scores
    scores = normalize_scores(candidates)

    # Write CSV
    print(f"Writing {OUTPUT} ...")
    with open(OUTPUT, "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["candidate_id", "rank", "score", "reasoning"])

        for i, candidate in enumerate(candidates):
            cand_id  = candidate["candidate_id"]
            rank     = candidate["rank"]
            score    = scores[i]
            reasoning = build_reasoning(candidate)

            writer.writerow([cand_id, rank, score, reasoning])

    print(f"Done. Written {len(candidates)} rows to {OUTPUT}")
    print(f"\nFirst 5 rows preview:")

    with open(OUTPUT, "r", encoding="utf-8") as f:
        for i, line in enumerate(f):
            if i > 5:
                break
            print(f"  {line.strip()[:120]}")

    print(f"\nNow validate it by running:")
    print(f"  python validate_submission.py submission.csv")