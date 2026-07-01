"""
Step 3: Rank all 100K candidates against the Job Description.

Combines:
  - Semantic similarity (JD embedding vs candidate embeddings)
  - Hard disqualifiers (honeypot, consulting-only career)
  - Soft penalties/boosts based on behavioral signals from the JD itself

No hardcoded title lists — everything is driven by the JD and signals.

Output: top100.json
"""

import json
import os
import numpy as np
from sentence_transformers import SentenceTransformer
from docx import Document

# ── paths ──────────────────────────────────────────────────────────────────
BASE_DIR     = os.path.dirname(os.path.abspath(__file__))
PARSED_PATH  = os.path.join(BASE_DIR, "candidates_parsed.jsonl")
EMB_PATH     = os.path.join(BASE_DIR, "embeddings.npy")
IDS_PATH     = os.path.join(BASE_DIR, "candidate_ids.json")
JD_DOCX_PATH = os.path.join(BASE_DIR, "job_description.docx")
OUT_PATH     = os.path.join(BASE_DIR, "top100.json")

MODEL_NAME = "all-MiniLM-L6-v2"
TOP_N      = 100


# ── JD loader ──────────────────────────────────────────────────────────────

def load_jd_text(docx_path):
    """Extract full text from job_description.docx."""
    if not os.path.exists(docx_path):
        raise FileNotFoundError(
            f"job_description.docx not found at {docx_path}."
        )
    doc = Document(docx_path)
    paragraphs = [p.text.strip() for p in doc.paragraphs if p.text.strip()]
    full_text = "\n".join(paragraphs)
    print(f"Loaded JD: {len(paragraphs)} paragraphs, {len(full_text):,} characters")
    return full_text


def embed_long_text(text, model, max_words=150):
    """
    Chunk long text into 150-word pieces, embed each, average + renormalize.
    Prevents silent truncation at the model's 256-token limit.
    """
    words  = text.split()
    chunks = [" ".join(words[i:i + max_words])
              for i in range(0, len(words), max_words)]
    chunks = [c for c in chunks if c.strip()]
    print(f"JD split into {len(chunks)} chunks for embedding")

    chunk_embeddings = model.encode(chunks, normalize_embeddings=True)
    avg = np.mean(chunk_embeddings, axis=0)
    return avg / np.linalg.norm(avg)


def extract_role_keywords(jd_text):
    """
    Extract the target role description from the JD text.
    We look for the first paragraph that describes the role title/function.
    Returns a short text representing what the JD is hiring for.
    Used to build a role embedding for title relevance checking.
    """
    # Take the first 300 words of the JD — this is where role description lives
    words = jd_text.split()
    role_context = " ".join(words[:300])
    return role_context


def build_title_embeddings(candidate_ids, meta_lookup, model):
    """
    Embed all candidate current titles in one batch.
    Returns a dict: candidate_id → title_embedding
    """
    print("Building title embeddings for relevance check...")
    ids_list   = list(candidate_ids)
    titles     = [meta_lookup[cid]["current_title"] for cid in ids_list
                  if cid in meta_lookup]
    valid_ids  = [cid for cid in ids_list if cid in meta_lookup]

    # Embed all titles in one batch — titles are short so no chunking needed
    title_embs = model.encode(titles, normalize_embeddings=True,
                               show_progress_bar=False, batch_size=512)

    result = {}
    for cid, emb in zip(valid_ids, title_embs):
        result[cid] = emb

    print(f"Title embeddings built for {len(result):,} candidates.")
    return result




def compute_signal_multiplier(meta, title_sim=None):
    """
    Returns (multiplier, reasons_list, is_disqualified).

    title_sim: cosine similarity between candidate's current title
               and the JD role description. None = skip title check.

    Multiplier logic:
    - Hard disqualifiers (honeypot, consulting-only) → score = 0, removed
    - Soft penalties multiply the score DOWN (values < 1.0)
    - Boosts multiply the score UP (values > 1.0)

    No hardcoded title lists. Penalties come from:
    - Title relevance: title embedding similarity to JD role description
    - Wrong technical domain (CV/Speech/Robotics) — JD explicitly says this
    - YOE outside band — JD says flexible so soft penalty only
    - Availability signals — inactive, not open to work, low response rate
    - Location — not in target city and unwilling to relocate
    - Notice period — JD prefers sub-30 days
    Boosts come from:
    - Product company experience — JD explicitly values this
    - Strong AI/IR skill depth
    """
    reasons = []

    # ── HARD DISQUALIFIERS ──
    if meta["is_honeypot"]:
        return 0.0, [f"DISQUALIFIED: fake profile — {meta['honeypot_flags']}"], True

    if meta["consulting_only"]:
        return 0.0, ["DISQUALIFIED: entire career at IT-services/consulting firms"], True

    mult = 1.0

    # ── title relevance check (JD-driven, not hardcoded) ──
    # We compare the candidate's current title embedding against
    # the JD role description embedding. Low similarity = title mismatch.
    # Threshold calibrated on observed results:
    #   Recommendation Systems Engineer → ~0.55+ (good match)
    #   Accountant, HR Manager          → ~0.25-0.35 (bad match)
    if title_sim is not None:
        if title_sim < 0.30:
            mult *= 0.10
            reasons.append(
                f"Title '{meta['current_title']}' has very low relevance to JD role "
                f"(title similarity: {title_sim:.2f})"
            )
        elif title_sim < 0.40:
            mult *= 0.40
            reasons.append(
                f"Title '{meta['current_title']}' has low relevance to JD role "
                f"(title similarity: {title_sim:.2f})"
            )

    # ── wrong technical domain ──
    # JD says: "primary expertise in CV/speech/robotics without NLP/IR exposure"
    if meta["wrong_domain_dominant"]:
        mult *= 0.15
        reasons.append(
            f"Wrong domain: primary skills are {meta['wrong_domain_skills']} "
            f"(CV/Speech/Robotics), not NLP/IR"
        )

    # ── years of experience ──
    # JD says range is flexible — soft penalty only
    if not meta["yoe_in_range"]:
        mult *= 0.7
        reasons.append(f"YOE {meta['yoe']} outside ideal 4-11yr range (JD flexible)")

    # ── availability ──
    days = meta["last_active_days"]
    if days > 365:
        mult *= 0.2
        reasons.append(f"Inactive {days} days — likely not in job market")
    elif days > 180:
        mult *= 0.5
        reasons.append(f"Inactive {days} days — availability uncertain")
    elif days > 90:
        mult *= 0.8
        reasons.append(f"Inactive {days} days — moderately active")

    if not meta["open_to_work"]:
        mult *= 0.7
        reasons.append("Not flagged as open to work")

    if meta["response_rate"] < 0.10:
        mult *= 0.7
        reasons.append(f"Very low recruiter response rate ({meta['response_rate']:.0%})")
    elif meta["response_rate"] < 0.25:
        mult *= 0.85
        reasons.append(f"Low recruiter response rate ({meta['response_rate']:.0%})")

    # ── notice period ──
    # JD says sub-30 days preferred, 30+ still in scope but higher bar
    if meta["notice_days"] > 60:
        mult *= 0.75
        reasons.append(f"Long notice period: {meta['notice_days']} days")
    elif meta["notice_days"] > 30:
        mult *= 0.85
        reasons.append(f"Notice period {meta['notice_days']} days (JD prefers <30)")

    # ── location ──
    if not meta["locationok"]:
        mult *= 0.6
        reasons.append(
            f"Not in target location ({meta['location']}) "
            f"and not willing to relocate"
        )

    # ── boosts ──
    if meta["product_exp"]:
        mult *= 1.15
        reasons.append("Product-company experience (boost)")

    if meta["ai_skill_count"] >= 5:
        mult *= 1.10
        reasons.append(f"Strong AI/IR skill depth: {meta['ai_skill_count']} core skills")
    elif meta["ai_skill_count"] >= 3:
        mult *= 1.05
        reasons.append(f"Moderate AI/IR skill depth: {meta['ai_skill_count']} core skills")

    if meta["github_score"] > 70:
        mult *= 1.05
        reasons.append(f"High GitHub activity score ({meta['github_score']})")

    if meta["saved_by_recruiters"] > 5:
        mult *= 1.05
        reasons.append(f"Saved by {meta['saved_by_recruiters']} recruiters recently")

    return mult, reasons, False


def build_reason_string(meta, semantic_score, signal_reasons):
    """Build a fact-grounded explanation from actual candidate data."""
    parts = []

    # Core identity
    parts.append(
        f"{meta['current_title']} at {meta['current_company']}, "
        f"{meta['yoe']:.1f} years experience."
    )

    # Semantic match
    parts.append(f"Semantic match to JD: {semantic_score:.2f}.")

    # AI skills
    if meta["ai_skills"]:
        parts.append(f"Matched AI/IR skills: {', '.join(sorted(meta['ai_skills'])[:6])}.")

    # Location
    if meta["in_target_location"]:
        parts.append(f"Located in target city ({meta['location']}).")
    elif meta["willing_to_relocate"]:
        parts.append(f"Willing to relocate from {meta['location']}.")

    # Availability
    parts.append(
        f"Last active {meta['last_active_days']} days ago. "
        f"Notice: {meta['notice_days']} days."
    )

    # Positives and concerns from signal reasons
    concerns  = [r for r in signal_reasons if any(
        w in r.lower() for w in ["disqualified", "wrong", "inactive",
                                  "low", "not ", "outside", "long notice"]
    )]
    positives = [r for r in signal_reasons if r not in concerns]

    if positives:
        parts.append("Positives: " + "; ".join(positives) + ".")
    if concerns:
        parts.append("Concerns: " + "; ".join(concerns) + ".")

    return " ".join(parts)


# ── main ───────────────────────────────────────────────────────────────────

def load_meta_lookup(parsed_path):
    print("Loading candidate metadata...")
    lookup = {}
    with open(parsed_path, "r", encoding="utf-8") as f:
        for line in f:
            rec = json.loads(line)
            lookup[rec["candidate_id"]] = rec["meta"]
    print(f"Loaded {len(lookup):,} candidates.")
    return lookup


if __name__ == "__main__":
    # Check all required files exist
    for p in [PARSED_PATH, EMB_PATH, IDS_PATH, JD_DOCX_PATH]:
        if not os.path.exists(p):
            print(f"ERROR: required file not found:\n  {p}")
            exit(1)

    # Load metadata
    meta_lookup = load_meta_lookup(PARSED_PATH)

    # Load embeddings
    print("\nLoading embeddings...")
    embeddings = np.load(EMB_PATH)
    with open(IDS_PATH, "r", encoding="utf-8") as f:
        candidate_ids = json.load(f)
    print(f"Embeddings shape: {embeddings.shape}")

    # Load and embed JD
    print("\nLoading job_description.docx...")
    jd_text = load_jd_text(JD_DOCX_PATH)
    print(f"\nLoading model: {MODEL_NAME}")
    model = SentenceTransformer(MODEL_NAME)
    jd_embedding = embed_long_text(jd_text, model)

    # Build role embedding for title relevance check
    role_text     = extract_role_keywords(jd_text)
    role_embedding = model.encode([role_text], normalize_embeddings=True)[0]
    print(f"Role context for title check: '{role_text[:100]}...'")

    # Build title embeddings for all candidates
    title_embeddings = build_title_embeddings(candidate_ids, meta_lookup, model)

    # Compute semantic similarity for all 100K
    print("\nComputing semantic similarity...")
    semantic_scores = embeddings @ jd_embedding

    # Score every candidate
    print("Applying signal multipliers...")
    results = []
    disqualified = 0

    for idx, cand_id in enumerate(candidate_ids):
        meta = meta_lookup.get(cand_id)
        if meta is None:
            continue

        sem_score  = float(semantic_scores[idx])
        title_emb  = title_embeddings.get(cand_id)
        title_sim  = float(np.dot(title_emb, role_embedding)) if title_emb is not None else None

        mult, signal_reasons, is_disq = compute_signal_multiplier(meta, title_sim=title_sim)

        if is_disq:
            disqualified += 1
            continue

        results.append({
            "candidate_id":   cand_id,
            "final_score":    sem_score * mult,
            "semantic_score": sem_score,
            "multiplier":     mult,
            "meta":           meta,
            "signal_reasons": signal_reasons,
            "title_sim":      round(title_sim, 3) if title_sim else None,
        })

    print(f"\nDisqualified : {disqualified:,}")
    print(f"Scored       : {len(results):,}")

    # Sort and take top 100
    results.sort(key=lambda r: r["final_score"], reverse=True)
    top100 = results[:TOP_N]

    # Build output
    output = []
    for rank, r in enumerate(top100, start=1):
        reason = build_reason_string(
            r["meta"], r["semantic_score"], r["signal_reasons"]
        )
        output.append({
            "rank":           rank,
            "candidate_id":   r["candidate_id"],
            "final_score":    round(r["final_score"], 4),
            "semantic_score": round(r["semantic_score"], 4),
            "multiplier":     round(r["multiplier"], 4),
            "title_sim":      r.get("title_sim"),
            "reason":         reason,
        })

    with open(OUT_PATH, "w", encoding="utf-8") as f:
        json.dump(output, f, indent=2)

    print(f"\nSaved top {TOP_N} to {OUT_PATH}")
    print("\n=== TOP 10 PREVIEW ===")
    for r in output[:10]:
        print(f"\n#{r['rank']} {r['candidate_id']} | "
              f"semantic={r['semantic_score']} | "
              f"title_sim={r['title_sim']} | "
              f"multiplier={r['multiplier']} | "
              f"final={r['final_score']}")
        print(f"   {r['reason'][:300]}")