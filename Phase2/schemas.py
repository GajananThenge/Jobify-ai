"""
Phase 2 — Job & Match Schemas.
"""

from typing import Optional
from pydantic import BaseModel, Field


class JobDescription(BaseModel):
    """A single job listing — either scraped or manually added."""
    id: str = ""
    title: str
    company: str
    location: str = ""
    description: str = Field(description="Full JD text")
    skills_required: list[str] = Field(default_factory=list)
    skills_preferred: list[str] = Field(default_factory=list)
    experience_min: Optional[float] = None
    experience_max: Optional[float] = None
    ctc_min_lpa: Optional[float] = None
    ctc_max_lpa: Optional[float] = None
    domain: str = ""
    source: str = ""           # naukri, linkedin, manual, etc.
    url: str = ""
    posted_date: str = ""


class KeywordMatchDetails(BaseModel):
    skill_overlap_score: float = 0.0
    matched_skills: list[str] = Field(default_factory=list)
    missing_skills: list[str] = Field(default_factory=list)
    domain_score: float = 0.0
    experience_score: float = 0.0
    title_score: float = 0.0


class SemanticMatchDetails(BaseModel):
    project_jd_similarity: float = 0.0
    skill_context_similarity: float = 0.0
    overall_semantic_score: float = 0.0


class LLMRankDetails(BaseModel):
    fit_score: float = 0.0         # 0-10
    strengths: list[str] = Field(default_factory=list)
    gaps: list[str] = Field(default_factory=list)
    recommendation: str = ""       # strong_apply, apply, maybe, skip
    reasoning: str = ""


class MatchResult(BaseModel):
    """Complete match output for one job."""
    job: JobDescription

    # Stage scores
    keyword_score: float = 0.0       # 0-1
    semantic_score: float = 0.0      # 0-1
    llm_score: float = 0.0           # 0-1 (normalized from 0-10)
    final_score: float = 0.0         # 0-1 weighted blend

    # Detailed breakdowns
    keyword_details: KeywordMatchDetails = Field(default_factory=KeywordMatchDetails)
    semantic_details: SemanticMatchDetails = Field(default_factory=SemanticMatchDetails)
    llm_details: LLMRankDetails = Field(default_factory=LLMRankDetails)

    verdict: str = ""                # strong_apply, apply, maybe, skip


class MatchReport(BaseModel):
    """Full output of Phase 2 — all jobs ranked."""
    candidate_name: str
    total_jobs_analyzed: int = 0
    strong_apply: list[MatchResult] = Field(default_factory=list)
    apply: list[MatchResult] = Field(default_factory=list)
    maybe: list[MatchResult] = Field(default_factory=list)
    skip: list[MatchResult] = Field(default_factory=list)
