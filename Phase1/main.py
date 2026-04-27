"""
Resume Intelligence — Main Entry Point.

Usage:
    python main.py resume.pdf
    python main.py resume.pdf --provider openai
    python main.py resume.pdf --output my_profile.json

Pipeline:
    resume.pdf → extract text → parse → keywords → summarize → profile.json
"""

import argparse
import json
import logging
import sys
from pathlib import Path

from dotenv import load_dotenv

from pdf_extractor import extract_text
from analyzer import analyze_resume


def main():
    parser = argparse.ArgumentParser(
        description="Resume Intelligence — Parse, extract keywords, and summarize your resume."
    )
    parser.add_argument(
        "resume",
        help="Path to the resume PDF file",
    )
    parser.add_argument(
        "--output", "-o",
        default="output/profile.json",
        help="Output JSON path (default: output/profile.json)",
    )
    parser.add_argument(
        "--provider", "-p",
        default=None,
        help="LLM provider override (e.g. openai, euri, ollama). Default: uses llm_config.yaml",
    )
    parser.add_argument(
        "--verbose", "-v",
        action="store_true",
        help="Enable debug logging",
    )

    args = parser.parse_args()

    # Load environment variables from .env
    load_dotenv()

    # Setup logging
    level = logging.DEBUG if args.verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(asctime)s | %(levelname)-7s | %(message)s",
        datefmt="%H:%M:%S",
    )
    logger = logging.getLogger(__name__)

    # ── Step 1: Extract text from PDF ──
    logger.info("=" * 60)
    logger.info("RESUME INTELLIGENCE PIPELINE")
    logger.info("=" * 60)
    logger.info("Input:    %s", args.resume)
    logger.info("Output:   %s", args.output)
    logger.info("Provider: %s", args.provider or "(from llm_config.yaml)")
    logger.info("-" * 60)

    try:
        resume_text = extract_text(args.resume)
        logger.info("✓ PDF extracted: %d characters", len(resume_text))
    except (FileNotFoundError, ValueError) as e:
        logger.error("✗ %s", e)
        sys.exit(1)

    # ── Step 2: Run the 3-stage analysis ──
    try:
        profile = analyze_resume(resume_text, provider=args.provider)
    except Exception as e:
        logger.error("✗ Analysis failed: %s", e)
        sys.exit(1)

    # ── Step 3: Save to JSON ──
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        profile.model_dump_json(indent=2),
        encoding="utf-8",
    )

    # ── Print summary to terminal ──
    logger.info("-" * 60)
    logger.info("✓ DONE — Profile saved to: %s", output_path)
    logger.info("-" * 60)

    print("\n" + "=" * 60)
    print(f"  {profile.name}")
    print(f"  {profile.current_role} @ {profile.current_company}")
    print(f"  {profile.total_experience_years} years | {profile.seniority_level}")
    print(f"  Location: {profile.location}")
    print("=" * 60)

    print(f"\n📋 ELEVATOR PITCH:")
    print(f"  {profile.summary.elevator_pitch}")

    print(f"\n🔑 TOP SKILLS ({len(profile.skills)} total):")
    expert_skills = [s for s in profile.skills if s.proficiency == "expert"]
    advanced_skills = [s for s in profile.skills if s.proficiency == "advanced"]
    if expert_skills:
        print(f"  Expert:   {', '.join(s.name for s in expert_skills[:8])}")
    if advanced_skills:
        print(f"  Advanced: {', '.join(s.name for s in advanced_skills[:8])}")

    print(f"\n🏷️  KEYWORDS:")
    kw = profile.keywords
    print(f"  Technical:  {', '.join(kw.technical_skills[:10])}")
    print(f"  Domain:     {', '.join(kw.domain_keywords[:8])}")
    print(f"  Tools:      {', '.join(kw.tools_platforms[:8])}")

    print(f"\n🎯 TARGET ROLES: {', '.join(profile.target_roles[:5])}")
    print(f"🏢 DOMAINS: {', '.join(profile.preferred_domains[:5])}")
    print(f"📈 TRAJECTORY: {profile.career_trajectory}")

    print(f"\n💪 SELLING POINTS:")
    for i, point in enumerate(profile.summary.strongest_selling_points[:5], 1):
        print(f"  {i}. {point}")

    print(f"\n📁 Full profile: {output_path}")
    print()


if __name__ == "__main__":
    main()
