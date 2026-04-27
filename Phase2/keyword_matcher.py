"""
Stage 1: Keyword Matcher — Fast, deterministic scoring.

Scores each JD against the candidate profile across 4 dimensions:
  - Skill overlap (required + preferred skills vs candidate skills)
  - Domain fit (JD domain vs candidate domains)
  - Experience fit (JD exp range vs candidate years)
  - Title/seniority match
"""

import logging
from schemas import JobDescription, KeywordMatchDetails

logger = logging.getLogger(__name__)


class KeywordMatcher:

    def __init__(
        self,
        skill_weight: float = 0.45,
        domain_weight: float = 0.20,
        experience_weight: float = 0.15,
        title_weight: float = 0.20,
    ):
        self.weights = {
            "skill": skill_weight,
            "domain": domain_weight,
            "experience": experience_weight,
            "title": title_weight,
        }

    def score(self, profile: dict, job: JobDescription) -> tuple[float, KeywordMatchDetails]:
        """
        Score a job against the candidate profile.

        Args:
            profile: The profile.json dict from Phase 1.
            job: A JobDescription to evaluate.

        Returns:
            (score 0-1, detailed breakdown)
        """
        details = KeywordMatchDetails()

        # ── Skill Overlap ──────────────────────────────────────────────
        candidate_skills = set()

        # Pull from keywords (broader, includes variations)
        kw = profile.get("keywords", {})
        for key in ["technical_skills", "domain_keywords", "tools_platforms",
                     "methodologies", "certifications"]:
            for s in kw.get(key, []):
                candidate_skills.add(s.lower().strip())

        # Also pull from skills array
        for s in profile.get("skills", []):
            candidate_skills.add(s.get("name", "").lower().strip())

        # JD skills (from structured fields + full text)
        jd_skills = set()
        for s in job.skills_required + job.skills_preferred:
            jd_skills.add(s.lower().strip())

        # Also scan the full JD text for candidate skills
        jd_text_lower = job.description.lower()

        matched = set()
        for skill in candidate_skills:
            if not skill:
                continue
            if skill in jd_skills:
                matched.add(skill)
            elif len(skill) > 2 and skill in jd_text_lower:
                matched.add(skill)

        total_jd_skills = len(jd_skills) if jd_skills else len(candidate_skills)
        details.skill_overlap_score = len(matched) / max(total_jd_skills, 1)
        details.matched_skills = sorted(matched)
        details.missing_skills = sorted(jd_skills - matched) if jd_skills else []

        # ── Domain Fit ─────────────────────────────────────────────────
        candidate_domains = {d.lower() for d in profile.get("preferred_domains", [])}
        domain_kw = {d.lower() for d in kw.get("domain_keywords", [])}

        jd_domain = job.domain.lower()
        domain_hit = any(
            d in jd_domain or d in jd_text_lower
            for d in (candidate_domains | domain_kw)
        )
        details.domain_score = 1.0 if domain_hit else 0.0

        # ── Experience Fit ─────────────────────────────────────────────
        candidate_exp = profile.get("total_experience_years", 0)
        if job.experience_min is not None and job.experience_max is not None:
            if job.experience_min <= candidate_exp <= job.experience_max:
                details.experience_score = 1.0
            elif candidate_exp > job.experience_max:
                # Overqualified — partial score
                gap = candidate_exp - job.experience_max
                details.experience_score = max(0.3, 1.0 - gap * 0.1)
            else:
                gap = job.experience_min - candidate_exp
                details.experience_score = max(0.0, 1.0 - gap * 0.2)
        elif job.experience_min is not None:
            details.experience_score = 1.0 if candidate_exp >= job.experience_min else 0.5
        else:
            details.experience_score = 0.7  # Unknown — neutral

        # ── Title / Seniority Match ────────────────────────────────────
        target_roles = {r.lower() for r in profile.get("target_roles", [])}
        job_titles = {t.lower() for t in kw.get("job_titles", [])}
        all_targets = target_roles | job_titles

        jd_title_lower = job.title.lower()
        title_match = any(t in jd_title_lower for t in all_targets)

        seniority_kw = {"senior", "lead", "principal", "staff", "avp", "head", "manager", "director"}
        candidate_seniority = profile.get("seniority_level", "").lower()
        jd_seniority_words = seniority_kw & set(jd_title_lower.split())

        if title_match:
            details.title_score = 1.0
        elif jd_seniority_words and candidate_seniority in jd_seniority_words:
            details.title_score = 0.7
        elif jd_seniority_words:
            details.title_score = 0.4
        else:
            details.title_score = 0.5

        # ── Weighted Total ─────────────────────────────────────────────
        total = (
            self.weights["skill"] * details.skill_overlap_score
            + self.weights["domain"] * details.domain_score
            + self.weights["experience"] * details.experience_score
            + self.weights["title"] * details.title_score
        )

        return round(total, 3), details
