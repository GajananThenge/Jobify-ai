"""
Resume Intelligence — Pydantic schemas.
Defines the structured JSON output for the entire Phase 1 pipeline.
"""

from typing import Optional
from pydantic import BaseModel, Field


# ── Skill Model ────────────────────────────────────────────────────────────

class Skill(BaseModel):
    name: str = Field(description="Skill name, e.g. 'XGBoost', 'Risk Modeling'")
    category: str = Field(description="One of: technical, domain, soft, tool, certification")
    proficiency: str = Field(description="One of: beginner, intermediate, advanced, expert")
    years_used: Optional[float] = Field(default=None, description="Approx years of experience")
    context: str = Field(default="", description="Where/how this skill was used")


# ── Work Experience ────────────────────────────────────────────────────────

class WorkExperience(BaseModel):
    company: str
    role: str
    duration: str = Field(description="e.g. 'Jan 2022 - Present'")
    domain: str = Field(default="", description="Industry domain: banking, telecom, etc.")
    location: str = ""
    highlights: list[str] = Field(default_factory=list, description="Key achievements")
    technologies: list[str] = Field(default_factory=list, description="Tech used in this role")


# ── Education ──────────────────────────────────────────────────────────────

class Education(BaseModel):
    degree: str
    institution: str
    year: str = ""
    specialization: str = ""


# ── Certification ──────────────────────────────────────────────────────────

class Certification(BaseModel):
    name: str
    issuer: str = ""
    year: str = ""


# ── Project ────────────────────────────────────────────────────────────────

class Project(BaseModel):
    name: str
    description: str = Field(description="1-2 sentence summary of what was built/achieved")
    technologies: list[str] = Field(default_factory=list)
    domain: str = ""
    impact: str = Field(default="", description="Measurable outcome if mentioned")


# ── Keyword Extraction ─────────────────────────────────────────────────────

class ExtractedKeywords(BaseModel):
    technical_skills: list[str] = Field(default_factory=list, description="Languages, frameworks, libraries, tools")
    domain_keywords: list[str] = Field(default_factory=list, description="Industry terms: AML, risk, compliance, etc.")
    methodologies: list[str] = Field(default_factory=list, description="Agile, CI/CD, MLOps, etc.")
    soft_skills: list[str] = Field(default_factory=list, description="Leadership, communication, etc.")
    job_titles: list[str] = Field(default_factory=list, description="Titles held or targeted")
    certifications: list[str] = Field(default_factory=list, description="AWS, GCP, PMP, etc.")
    tools_platforms: list[str] = Field(default_factory=list, description="AWS, Azure, Databricks, etc.")


# ── Summary ────────────────────────────────────────────────────────────────

class ResumeSummary(BaseModel):
    elevator_pitch: str = Field(description="2-3 line candidate pitch for recruiters")
    professional_summary: str = Field(description="4-6 line detailed summary")
    experience_narrative: str = Field(description="Career progression story in 3-5 sentences")
    strongest_selling_points: list[str] = Field(default_factory=list, description="Top 3-5 unique strengths")


# ── Full Profile (top-level output) ────────────────────────────────────────

class ResumeProfile(BaseModel):
    """Complete structured output from the resume intelligence pipeline."""

    # Basic info
    name: str
    email: str = ""
    phone: str = ""
    location: str = ""
    linkedin: str = ""
    github: str = ""
    portfolio: str = ""

    # Experience
    total_experience_years: float = 0.0
    current_role: str = ""
    current_company: str = ""
    work_experience: list[WorkExperience] = Field(default_factory=list)

    # Education & Certs
    education: list[Education] = Field(default_factory=list)
    certifications: list[Certification] = Field(default_factory=list)

    # Skills (categorized + proficiency-tagged)
    skills: list[Skill] = Field(default_factory=list)

    # Projects
    projects: list[Project] = Field(default_factory=list)

    # Keywords (for matching engines)
    keywords: ExtractedKeywords = Field(default_factory=ExtractedKeywords)

    # Summaries (LLM-generated)
    summary: ResumeSummary = Field(default_factory=lambda: ResumeSummary(
        elevator_pitch="", professional_summary="",
        experience_narrative="", strongest_selling_points=[]
    ))

    # Inferred metadata
    target_roles: list[str] = Field(default_factory=list, description="Roles this person should apply for")
    preferred_domains: list[str] = Field(default_factory=list)
    seniority_level: str = Field(default="", description="junior, mid, senior, lead, executive")
    career_trajectory: str = Field(default="", description="e.g. 'IC → Lead', 'Analyst → DS → Lead DS'")
