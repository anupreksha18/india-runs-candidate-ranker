"""
Step 1: Parse all 100K candidates and build embedding text per candidate.
Output: candidates_parsed.jsonl — one line per candidate with:
  - candidate_id
  - embedding_text  (what we'll embed)
  - meta            (signals + structured fields for scoring)
"""

import json
import os
from datetime import date, datetime

# ── paths ──────────────────────────────────────────────────────────────────
BASE_DIR   = os.path.dirname(os.path.abspath(__file__))
INPUT      = os.path.join(BASE_DIR, "candidates.jsonl")
OUTPUT     = os.path.join(BASE_DIR, "candidates_parsed.jsonl")

# ── constants ──────────────────────────────────────────────────────────────
CONSULTING_FIRMS = {
    "tcs", "infosys", "wipro", "accenture", "cognizant", "capgemini",
    "hcl", "mphasis", "hexaware", "tech mahindra", "mindtree", "l&t infotech",
    "ltimindtree", "niit", "mastech", "kpit", "zensar", "birlasoft"
}

WRONG_DOMAIN_SKILLS = {
    "computer vision", "image classification", "object detection",
    "image segmentation", "speech recognition", "speech synthesis",
    "tts", "asr", "robotics", "ros", "slam", "lidar",
    "3d reconstruction", "pose estimation"
}

AI_CORE_SKILLS = {
    "embeddings", "vector database", "vector search", "semantic search",
    "retrieval", "information retrieval", "rag", "dense retrieval",
    "hybrid search", "sentence transformers", "faiss", "pinecone",
    "weaviate", "qdrant", "milvus", "chromadb", "opensearch", "elasticsearch",
    "ranking", "learning to rank", "reranking", "ndcg", "bm25",
    "llm", "large language model", "fine-tuning", "fine-tuning llms",
    "lora", "qlora", "peft", "hugging face", "hugging face transformers",
    "transformers", "bert", "nlp", "natural language processing",
    "pytorch", "tensorflow", "xgboost", "recommendation systems",
    "a/b testing", "evaluation framework", "offline evaluation"
}

PRODUCT_COMPANIES_SIGNALS = {
    "swiggy", "zomato", "razorpay", "phonepe", "paytm", "meesho",
    "flipkart", "amazon", "google", "microsoft", "meta", "apple",
    "uber", "ola", "dunzo", "cred", "urban company", "cars24",
    "delhivery", "zepto", "blinkit", "groww", "zerodha", "upstox",
    "freshworks", "zoho", "chargebee", "postman", "browserstack",
    "mad street den", "sarvam", "krutrim", "nvidia", "openai",
    "anthropic", "cohere", "mistral", "databricks", "snowflake",
    "initech", "globex", "hooli", "acme corp", "dunder mifflin",
    "umbrella corp", "wayne enterprises", "stark industries"
}


# ── helper functions ────────────────────────────────────────────────────────

def is_consulting_only(career_history):
    """True if entire career is at consulting/IT services firms."""
    if not career_history:
        return False
    non_consulting = 0
    for job in career_history:
        company  = job.get("company", "").lower()
        industry = job.get("industry", "").lower()
        if not any(cf in company for cf in CONSULTING_FIRMS):
            if "it services" not in industry and "consulting" not in industry:
                non_consulting += 1
    return non_consulting == 0


def has_product_experience(career_history):
    """Check if candidate has worked at a product company."""
    for job in career_history:
        company  = job.get("company", "").lower()
        industry = job.get("industry", "").lower()
        size     = job.get("company_size", "")
        if any(pc in company for pc in PRODUCT_COMPANIES_SIGNALS):
            return True
        if ("it services" not in industry and
                "consulting" not in industry and
                size in ["201-500", "501-1000", "1001-5000", "5001-10000", "10001+"]):
            return True
    return False


def detect_honeypot(candidate):
    """Detect impossible / fake profiles."""
    flags  = []
    skills = candidate.get("skills", [])

    expert_count = 0
    for skill in skills:
        prof = skill.get("proficiency", "")
        dur  = skill.get("duration_months", 0)
        if prof == "expert":
            expert_count += 1
            if dur < 6:
                flags.append(f"expert_skill_zero_duration:{skill['name']}")

    if expert_count >= 8:
        flags.append(f"too_many_experts:{expert_count}")

    yoe = candidate["profile"].get("years_of_experience", 0)
    total_career_months = sum(
        j.get("duration_months", 0) for j in candidate.get("career_history", [])
    )
    if total_career_months > (yoe * 12) + 24:
        flags.append(f"timeline_impossible:{total_career_months}mo_vs_{yoe}yr")

    return flags


def days_since_active(last_active_str):
    try:
        last  = datetime.strptime(last_active_str, "%Y-%m-%d").date()
        today = date(2026, 6, 17)
        return (today - last).days
    except Exception:
        return 999


def build_embedding_text(candidate):
    """
    Build the text that will be embedded for semantic similarity.
    Medium strategy: title + skills (with proficiency) + career descriptions.
    """
    parts   = []
    profile = candidate["profile"]

    parts.append(f"Current role: {profile.get('current_title', '')} at {profile.get('current_company', '')}")
    parts.append(f"Years of experience: {profile.get('years_of_experience', 0)}")
    parts.append(f"Industry: {profile.get('current_industry', '')}")

    summary = profile.get("summary", "")
    if summary:
        parts.append(f"Summary: {summary[:500]}")

    skills = candidate.get("skills", [])
    if skills:
        skill_strs = [
            f"{s['name']} ({s['proficiency']}, {s.get('duration_months', 0)}mo)"
            for s in skills
        ]
        parts.append("Skills: " + ", ".join(skill_strs))

    for job in candidate.get("career_history", []):
        job_text = (
            f"Role: {job.get('title','')} at {job.get('company','')} "
            f"({job.get('duration_months', 0)} months)"
        )
        desc = job.get("description", "")
        if desc:
            job_text += f". {desc[:400]}"
        parts.append(job_text)

    return "\n".join(parts)


def extract_meta(candidate):
    """Extract all structured signals needed for scoring."""
    profile  = candidate["profile"]
    signals  = candidate.get("redrob_signals", {})
    skills   = candidate.get("skills", [])
    career   = candidate.get("career_history", [])

    skill_names_lower = {s["name"].lower() for s in skills}
    ai_skill_matches  = skill_names_lower & AI_CORE_SKILLS
    wrong_domain      = skill_names_lower & WRONG_DOMAIN_SKILLS

    ai_skill_count       = len(ai_skill_matches)
    wrong_domain_count   = len(wrong_domain)
    wrong_domain_dominant = wrong_domain_count > 0 and wrong_domain_count >= ai_skill_count

    location     = profile.get("location", "").lower()
    country      = profile.get("country", "").lower()
    target_cities = [
        "pune", "noida", "delhi", "gurugram", "gurgaon",
        "hyderabad", "mumbai", "bangalore", "bengaluru"
    ]
    in_target_location  = country == "india" and any(city in location for city in target_cities)
    willing_to_relocate = signals.get("willing_to_relocate", False)

    last_active_days     = days_since_active(signals.get("last_active_date", "2020-01-01"))
    response_rate        = signals.get("recruiter_response_rate", 0)
    open_to_work         = signals.get("open_to_work_flag", False)
    notice_days          = signals.get("notice_period_days", 90)
    interview_completion = signals.get("interview_completion_rate", 0)

    yoe          = profile.get("years_of_experience", 0)
    yoe_in_range = 4 <= yoe <= 11

    honeypot_flags  = detect_honeypot(candidate)
    consulting_only = is_consulting_only(career)
    product_exp     = has_product_experience(career)

    return {
        "candidate_id":          candidate["candidate_id"],
        "current_title":         profile.get("current_title", ""),
        "current_company":       profile.get("current_company", ""),
        "yoe":                   yoe,
        "location":              profile.get("location", ""),
        "country":               country,
        "in_target_location":    in_target_location,
        "willing_to_relocate":   willing_to_relocate,
        "locationok":            in_target_location or willing_to_relocate,
        "yoe_in_range":          yoe_in_range,
        "ai_skill_count":        ai_skill_count,
        "ai_skills":             list(ai_skill_matches),
        "wrong_domain_dominant": wrong_domain_dominant,
        "wrong_domain_skills":   list(wrong_domain),
        "consulting_only":       consulting_only,
        "product_exp":           product_exp,
        "last_active_days":      last_active_days,
        "open_to_work":          open_to_work,
        "response_rate":         response_rate,
        "notice_days":           notice_days,
        "interview_completion":  interview_completion,
        "github_score":          signals.get("github_activity_score", -1),
        "profile_completeness":  signals.get("profile_completeness_score", 0),
        "saved_by_recruiters":   signals.get("saved_by_recruiters_30d", 0),
        "honeypot_flags":        honeypot_flags,
        "is_honeypot":           len(honeypot_flags) > 0,
        "salary_max_lpa":        signals.get("expected_salary_range_inr_lpa", {}).get("max", 0),
    }


# ── main ───────────────────────────────────────────────────────────────────

def process_candidates(input_path, output_path):
    processed = 0
    with open(input_path, "r", encoding="utf-8") as fin, \
         open(output_path, "w", encoding="utf-8") as fout:
        for line in fin:
            line = line.strip()
            if not line:
                continue
            candidate = json.loads(line)
            out = {
                "candidate_id":   candidate["candidate_id"],
                "embedding_text": build_embedding_text(candidate),
                "meta":           extract_meta(candidate),
            }
            fout.write(json.dumps(out) + "\n")
            processed += 1
            if processed % 10000 == 0:
                print(f"  Processed {processed:,} candidates...", flush=True)
    return processed


if __name__ == "__main__":
    print(f"Input  : {INPUT}")
    print(f"Output : {OUTPUT}")

    if not os.path.exists(INPUT):
        print(f"\nERROR: candidates.jsonl not found at {INPUT}")
        print("Make sure candidates.jsonl is in the same folder as this script.")
        exit(1)

    print("\nStep 1: Parsing candidates and building embedding texts...")
    n = process_candidates(INPUT, OUTPUT)
    print(f"\nDone. {n:,} candidates written to {OUTPUT}")

    # Quick sanity check
    print("\nSanity check (first 3 records):")
    with open(OUTPUT, encoding="utf-8") as f:
        for i, line in enumerate(f):
            if i >= 3:
                break
            rec = json.loads(line)
            m   = rec["meta"]
            print(f"\n--- {rec['candidate_id']} ---")
            print(f"Title       : {m['current_title']}")
            print(f"YOE         : {m['yoe']} | In range: {m['yoe_in_range']}")
            print(f"AI skills   : {m['ai_skills']}")
            print(f"Consulting  : {m['consulting_only']}")
            print(f"Product exp : {m['product_exp']}")
            print(f"Honeypot    : {m['is_honeypot']} {m['honeypot_flags']}")
            print(f"Last active : {m['last_active_days']} days ago")
            print(f"Embed text  : {rec['embedding_text'][:200]}")