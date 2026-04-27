"""
Stage 3: LLM Re-ranker — Deep fit analysis using an LLM.

Takes the top candidates from keyword + semantic scoring and asks
an LLM to evaluate the match with reasoning, strengths, gaps, and
a final recommendation.

Only runs on jobs that pass the first two stages (saves tokens).
"""

import json
import logging
import os
import sys
from pathlib import Path
from typing import Optional

from openai import OpenAI
from dotenv import load_dotenv

load_dotenv()

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from schemas import LLMRankDetails

logger = logging.getLogger(__name__)


SYSTEM_PROMPT = """\
You are an expert career advisor and job-match analyst.
Given a candidate profile and a job description, evaluate how well they match.

Analyze:
1. How well the candidate's technical skills align with the JD requirements
2. Whether the candidate's domain experience fits
3. Whether seniority and experience levels match
4. Strengths the candidate brings that the JD values
5. Gaps where the candidate falls short

Return a JSON object:
{{
  "fit_score": 8.5,
  "strengths": [
    "Strong match: candidate has 3+ years of RAG experience, JD requires RAG",
    "Domain expertise in banking aligns perfectly with fintech focus"
  ],
  "gaps": [
    "JD requires Kubernetes experience, candidate doesn't mention it",
    "JD prefers PhD, candidate has M.Tech"
  ],
  "recommendation": "strong_apply",
  "reasoning": "2-3 sentence explanation of the overall fit"
}}

Rules for fit_score (0-10):
  9-10: Perfect match — skills, domain, seniority all align
  7-8:  Strong match — most requirements met, minor gaps
  5-6:  Decent match — core skills present but notable gaps
  3-4:  Weak match — some overlap but significant misalignment
  0-2:  Poor match — wrong domain, wrong level, or missing core skills

Rules for recommendation:
  "strong_apply": fit_score >= 7.5
  "apply": fit_score >= 5.5
  "maybe": fit_score >= 3.5
  "skip": fit_score < 3.5

Be honest and specific. Reference actual skills/projects from the profile
and actual requirements from the JD. No generic statements.

Return ONLY valid JSON. No markdown fences."""


USER_PROMPT = """\
Evaluate this candidate-job match:

--- CANDIDATE PROFILE ---
Name: {name}
Current Role: {current_role} at {current_company}
Experience: {experience} years
Seniority: {seniority}
Target Roles: {target_roles}
Preferred Domains: {domains}

Key Skills: {skills}

Recent Projects:
{projects}

Career Trajectory: {trajectory}

--- JOB DESCRIPTION ---
Title: {job_title}
Company: {job_company}
Location: {job_location}

{job_description}

Required Skills: {job_skills_required}
Preferred Skills: {job_skills_preferred}

--- KEYWORD MATCH (pre-computed) ---
Matched Skills: {matched_skills}
Missing Skills: {missing_skills}
Keyword Score: {keyword_score}
Semantic Score: {semantic_score}

Evaluate the fit and return JSON."""


class LLMReranker:

    def __init__(self, provider: Optional[str] = None):
        self.provider = provider

    def evaluate(
        self,
        profile: dict,
        job,              # JobDescription
        keyword_score: float,
        semantic_score: float,
        matched_skills: list[str],
        missing_skills: list[str],
    ) -> LLMRankDetails:
        """
        Deep LLM evaluation of candidate-job fit using OpenAI client.

        Returns LLMRankDetails with score, strengths, gaps, recommendation.
        """
        # Build project summaries for the prompt
        projects_text = ""
        for p in profile.get("projects", [])[:5]:
            projects_text += (
                f"- {p.get('name', '')}: {p.get('description', '')} "
                f"[{', '.join(p.get('technologies', []))}] "
                f"Impact: {p.get('impact', '')}\n"
            )

        # Top skills summary
        skills_list = []
        for s in profile.get("skills", []):
            skills_list.append(f"{s['name']} ({s.get('proficiency', 'unknown')})")
        skills_text = ", ".join(skills_list[:15])

        # Format the user message
        user_message = USER_PROMPT.format(
            name=profile.get("name", ""),
            current_role=profile.get("current_role", ""),
            current_company=profile.get("current_company", ""),
            experience=profile.get("total_experience_years", 0),
            seniority=profile.get("seniority_level", ""),
            target_roles=", ".join(profile.get("target_roles", [])),
            domains=", ".join(profile.get("preferred_domains", [])),
            skills=skills_text,
            projects=projects_text,
            trajectory=profile.get("career_trajectory", ""),
            job_title=job.title,
            job_company=job.company,
            job_location=job.location,
            job_description=job.description[:3000],  # Trim to save tokens
            job_skills_required=", ".join(job.skills_required[:15]),
            job_skills_preferred=", ".join(job.skills_preferred[:10]),
            matched_skills=", ".join(matched_skills[:15]),
            missing_skills=", ".join(missing_skills[:10]),
            keyword_score=f"{keyword_score:.2f}",
            semantic_score=f"{semantic_score:.2f}",
        )

        try:
            # Initialize OpenAI client for Euri
            api_key = os.getenv("EURI_API_KEY")
            if not api_key:
                raise ValueError("EURI_API_KEY environment variable not set")
            
            client = OpenAI(
                api_key=api_key,
                base_url="https://api.euron.one/api/v1/euri",
            )
            
            # Call the API with explicit max_tokens=2048
            response = client.chat.completions.create(
                model="gpt-4.1-nano",
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": user_message},
                ],
                temperature=0,
                max_tokens=2048,
            )
            
            content = response.choices[0].message.content.strip()

            # Strip markdown fences if present
            if content.startswith("```"):
                content = content.split("\n", 1)[1].rsplit("```", 1)[0].strip()

            data = json.loads(content)
            return LLMRankDetails(**data)

        except Exception as e:
            logger.error("LLM re-rank failed for %s @ %s: %s", job.title, job.company, e)
            # Fallback: derive recommendation from keyword + semantic scores
            avg = (keyword_score + semantic_score) / 2
            return LLMRankDetails(
                fit_score=avg * 10,
                strengths=["(LLM evaluation failed — using keyword/semantic scores)"],
                gaps=[],
                recommendation=_score_to_rec(avg * 10),
                reasoning=f"LLM call failed. Estimated from keyword ({keyword_score:.2f}) + semantic ({semantic_score:.2f}) scores.",
            )


def _score_to_rec(score: float) -> str:
    if score >= 7.5:
        return "strong_apply"
    elif score >= 5.5:
        return "apply"
    elif score >= 3.5:
        return "maybe"
    return "skip"
