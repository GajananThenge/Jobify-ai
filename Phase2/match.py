"""
Phase 2 — Job Matching Engine.

Pipeline:
  1. Load profile.json (from Phase 1)
  2. Scout/load job descriptions
  3. Stage 1: Keyword matching (fast filter)
  4. Stage 2: Semantic similarity (FAISS embeddings)
  5. Stage 3: LLM re-ranking (deep analysis, top candidates only)
  6. Output: match_report.json with all jobs ranked + detailed breakdowns

Usage:
    python match.py --profile path/to/profile.json
    python match.py --profile profile.json --jobs jobs_input.json
    python match.py --profile profile.json --scrape --location pune
"""

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Optional

from dotenv import load_dotenv

# Load environment variables from .env
load_dotenv()

# Add parent dir for llm_factory
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from schemas import (
    JobDescription, MatchResult, MatchReport,
    KeywordMatchDetails, SemanticMatchDetails, LLMRankDetails,
)
from job_scout import scout_jobs, load_manual_jobs, save_jobs
from keyword_matcher import KeywordMatcher
from semantic_matcher import SemanticMatcher
from llm_reranker import LLMReranker


logger = logging.getLogger(__name__)


# ── Config ─────────────────────────────────────────────────────────────────

DEFAULT_SEARCH_QUERIES = [
    "senior data scientist",
    "data scientist",
    "machine learning engineer",
    "ML engineer",
    "data scientist python",
    "data scientist AI",
    "AI specialist","AI engineer"
]

# Weights for final score blending
KEYWORD_WEIGHT = 0.30
SEMANTIC_WEIGHT = 0.30
LLM_WEIGHT = 0.40

# Only run LLM re-ranking on jobs above this combined score
LLM_RERANK_THRESHOLD = 0.35


# ══════════════════════════════════════════════════════════════════════════
# Main Pipeline
# ══════════════════════════════════════════════════════════════════════════

def run_matching(
    profile_path: str,
    jobs_path: Optional[str] = None,
    scrape: bool = False,
    location: str = "pune",
    output_path: str = "output/match_report.json",
    provider: Optional[str] = None,
):
    """
    Full matching pipeline.

    Args:
        profile_path: Path to profile.json from Phase 1.
        jobs_path: Path to manual jobs JSON (optional).
        scrape: Whether to scrape from Naukri.
        location: Target location for scraping.
        output_path: Where to save the match report.
        provider: LLM provider override.
    """

    # ── Load profile ───────────────────────────────────────────────────
    logger.info("=" * 60)
    logger.info("PHASE 2: JOB MATCHING ENGINE")
    logger.info("=" * 60)

    profile = json.loads(Path(profile_path).read_text(encoding="utf-8"))
    logger.info("Loaded profile: %s (%s years exp)",
                profile.get("name"), profile.get("total_experience_years"))

    # ── Load/scout jobs ────────────────────────────────────────────────
    jobs: list[JobDescription] = []

    if jobs_path:
        jobs.extend(load_manual_jobs(jobs_path))

    if scrape:
        queries = _generate_search_queries(profile)
        scraped = scout_jobs(
            queries, location=location,
            experience=int(profile.get("total_experience_years", 10)),
            use_naukri=True,
        )
        jobs.extend(scraped)
        save_jobs(scraped, "output/scraped_jobs.json")

    if not jobs:
        logger.error("No jobs to match! Provide --jobs or --scrape")
        sys.exit(1)

    logger.info("Total jobs to evaluate: %d", len(jobs))
    logger.info("-" * 60)

    # ── Stage 1: Keyword Matching ──────────────────────────────────────
    logger.info("Stage 1/3: Keyword matching...")
    kw_matcher = KeywordMatcher()

    stage1_results = []
    for job in jobs:
        kw_score, kw_details = kw_matcher.score(profile, job)
        stage1_results.append((job, kw_score, kw_details))

    stage1_results.sort(key=lambda x: x[1], reverse=True)
    logger.info("  Keyword scoring complete. Top: %.2f, Bottom: %.2f",
                stage1_results[0][1] if stage1_results else 0,
                stage1_results[-1][1] if stage1_results else 0)

    # ── Stage 2: Semantic Matching ─────────────────────────────────────
    logger.info("Stage 2/3: Semantic matching (FAISS)...")
    sem_matcher = SemanticMatcher(provider=provider)
    sem_matcher.build_candidate_index(profile)

    stage2_results = []
    for job, kw_score, kw_details in stage1_results:
        sem_scores = sem_matcher.score(job.description)
        sem_score = sem_scores["overall_semantic_score"]
        sem_details = SemanticMatchDetails(**sem_scores)
        stage2_results.append((job, kw_score, kw_details, sem_score, sem_details))

    stage2_results.sort(key=lambda x: (x[1] + x[3]) / 2, reverse=True)
    logger.info("  Semantic scoring complete.")

    # ── Stage 3: LLM Re-ranking (top candidates only) ─────────────────
    logger.info("Stage 3/3: LLM re-ranking (top candidates)...")
    reranker = LLMReranker(provider=provider)

    all_results: list[MatchResult] = []

    for job, kw_score, kw_details, sem_score, sem_details in stage2_results:
        combined_pre_llm = (kw_score + sem_score) / 2

        if combined_pre_llm >= LLM_RERANK_THRESHOLD:
            # Run LLM analysis
            llm_details = reranker.evaluate(
                profile, job,
                keyword_score=kw_score,
                semantic_score=sem_score,
                matched_skills=kw_details.matched_skills,
                missing_skills=kw_details.missing_skills,
            )
            llm_score = llm_details.fit_score / 10.0  # Normalize 0-10 → 0-1
            verdict = llm_details.recommendation

            final = (
                KEYWORD_WEIGHT * kw_score
                + SEMANTIC_WEIGHT * sem_score
                + LLM_WEIGHT * llm_score
            )
        else:
            # Skip LLM for low-scoring jobs
            llm_details = LLMRankDetails(
                fit_score=combined_pre_llm * 10,
                recommendation="skip",
                reasoning="Below threshold for LLM analysis",
            )
            llm_score = combined_pre_llm
            verdict = "skip"
            final = combined_pre_llm

        result = MatchResult(
            job=job.model_dump(),
            keyword_score=round(kw_score, 3),
            semantic_score=round(sem_score, 3),
            llm_score=round(llm_score, 3),
            final_score=round(final, 3),
            keyword_details=kw_details,
            semantic_details=sem_details,
            llm_details=llm_details,
            verdict=verdict,
        )
        all_results.append(result)

        logger.info(
            "  %s @ %s → kw=%.2f sem=%.2f llm=%.2f final=%.2f [%s]",
            job.title[:40], job.company[:20],
            kw_score, sem_score, llm_score, final, verdict,
        )

    # ── Sort and bucket ────────────────────────────────────────────────
    all_results.sort(key=lambda r: r.final_score, reverse=True)

    report = MatchReport(
        candidate_name=profile.get("name", ""),
        total_jobs_analyzed=len(all_results),
        strong_apply=[r for r in all_results if r.verdict == "strong_apply"],
        apply=[r for r in all_results if r.verdict == "apply"],
        maybe=[r for r in all_results if r.verdict == "maybe"],
        skip=[r for r in all_results if r.verdict == "skip"],
    )

    # ── Save report ────────────────────────────────────────────────────
    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(report.model_dump_json(indent=2), encoding="utf-8")

    # ── Print summary ──────────────────────────────────────────────────
    logger.info("-" * 60)
    logger.info("✓ MATCHING COMPLETE")
    logger.info("-" * 60)

    print(f"\n{'=' * 60}")
    print(f"  MATCH REPORT — {profile.get('name')}")
    print(f"  {len(all_results)} jobs analyzed")
    print(f"{'=' * 60}")

    print(f"\n🟢 STRONG APPLY ({len(report.strong_apply)}):")
    for r in report.strong_apply:
        _print_result(r)

    print(f"\n🔵 APPLY ({len(report.apply)}):")
    for r in report.apply:
        _print_result(r)

    print(f"\n🟡 MAYBE ({len(report.maybe)}):")
    for r in report.maybe[:5]:
        _print_result(r)

    print(f"\n⚪ SKIP ({len(report.skip)})")
    print(f"\n📁 Full report: {out_path}\n")


def _print_result(r: MatchResult):
    print(f"  {'─' * 50}")
    print(f"  {r.job.title} @ {r.job.company}")
    print(f"  Score: {r.final_score:.2f} (kw={r.keyword_score:.2f} sem={r.semantic_score:.2f} llm={r.llm_score:.2f})")
    print(f"  Matched: {', '.join(r.keyword_details.matched_skills[:8])}")
    if r.keyword_details.missing_skills:
        print(f"  Missing: {', '.join(r.keyword_details.missing_skills[:5])}")
    if r.llm_details.strengths:
        print(f"  ✓ {r.llm_details.strengths[0]}")
    if r.llm_details.gaps:
        print(f"  ✗ {r.llm_details.gaps[0]}")
    print(f"  → {r.llm_details.reasoning[:100]}")


def _generate_search_queries(profile: dict) -> list[str]:
    """Auto-generate search queries from the profile."""
    queries = list(DEFAULT_SEARCH_QUERIES)  # Start with defaults

    # Add role-specific queries (broaden them)
    for role in profile.get("target_roles", []):
        queries.append(role.lower())
        # Also add broader version
        if "data scientist" in role.lower():
            queries.append("data scientist")

    # Add domain-specific queries (only if common)
    common_domains = ["banking", "finance", "telecom", "retail"]
    for domain in profile.get("preferred_domains", []):
        if domain.lower() in common_domains:
            queries.append(f"data scientist {domain}")

    # Skip skill-specific queries as they make searches too niche
    # Add only if skill is very common
    kw = profile.get("keywords", {})
    top_tech = kw.get("technical_skills", [])[:3]
    for skill in top_tech:
        if skill.lower() in ["python", "machine learning", "AI"]:
            queries.append(f"data scientist {skill}")

    return list(set(queries))[:10]  # Cap at 10 queries


# ══════════════════════════════════════════════════════════════════════════
# CLI
# ══════════════════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(description="Phase 2: Job Matching Engine")
    parser.add_argument(
        "--profile", "-p", required=True,
        help="Path to profile.json from Phase 1",
    )
    parser.add_argument(
        "--jobs", "-j", default=None,
        help="Path to manual jobs JSON file",
    )
    parser.add_argument(
        "--scrape", "-s", action="store_true",
        help="Scrape jobs from Naukri",
    )
    parser.add_argument(
        "--location", "-l", default="pune",
        help="Location for job search (default: pune)",
    )
    parser.add_argument(
        "--output", "-o", default="output/match_report.json",
        help="Output report path",
    )
    parser.add_argument(
        "--provider", default=None,
        help="LLM provider override",
    )
    parser.add_argument(
        "--verbose", "-v", action="store_true",
    )

    args = parser.parse_args()

    level = logging.DEBUG if args.verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(asctime)s | %(levelname)-7s | %(message)s",
        datefmt="%H:%M:%S",
    )

    run_matching(
        profile_path=args.profile,
        jobs_path=args.jobs,
        scrape=args.scrape,
        location=args.location,
        output_path=args.output,
        provider=args.provider,
    )


if __name__ == "__main__":
    main()
