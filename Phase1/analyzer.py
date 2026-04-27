"""
Resume Analyzer — The brain of Phase 1.

Three-stage LLM pipeline:
  1. PARSE    → Extract structured data (work exp, education, skills, projects)
  2. KEYWORDS → Extract and categorize all keywords for matching engines
  3. SUMMARIZE → Generate elevator pitch, professional summary, narrative

Each stage has its own focused prompt for better accuracy.
"""

import json
import logging
import os
from typing import Optional

from openai import OpenAI
from dotenv import load_dotenv

from schemas import (
    ResumeProfile, ExtractedKeywords, ResumeSummary,
    Skill, WorkExperience, Education, Certification, Project,
)

load_dotenv()
logger = logging.getLogger(__name__)


# ══════════════════════════════════════════════════════════════════════════
# PROMPTS
# ══════════════════════════════════════════════════════════════════════════

PARSE_SYSTEM = """\
You are an expert resume parser. Extract structured information from the resume text.
Be precise — only extract what is explicitly mentioned. Do not infer or hallucinate.

Return a JSON object with these fields:
{{
  "name": "Full Name",
  "email": "",
  "phone": "",
  "location": "",
  "linkedin": "",
  "github": "",
  "portfolio": "",
  "total_experience_years": 0.0,
  "current_role": "",
  "current_company": "",
  "work_experience": [
    {{
      "company": "",
      "role": "",
      "duration": "Mon YYYY - Mon YYYY or Present",
      "domain": "industry domain",
      "location": "",
      "highlights": ["achievement 1", "achievement 2"],
      "technologies": ["tech1", "tech2"]
    }}
  ],
  "education": [
    {{"degree": "", "institution": "", "year": "", "specialization": ""}}
  ],
  "certifications": [
    {{"name": "", "issuer": "", "year": ""}}
  ],
  "projects": [
    {{
      "name": "",
      "description": "1-2 sentence summary",
      "technologies": [],
      "domain": "",
      "impact": "measurable outcome if mentioned"
    }}
  ],
  "skills": [
    {{
      "name": "skill name",
      "category": "technical|domain|soft|tool|certification",
      "proficiency": "beginner|intermediate|advanced|expert",
      "years_used": null,
      "context": "where/how used"
    }}
  ],
  "target_roles": ["roles this person should target"],
  "preferred_domains": ["domains they have experience in"],
  "seniority_level": "junior|mid|senior|lead|executive",
  "career_trajectory": "e.g. Analyst → Data Scientist → Lead DS"
}}

Rules for skill categorization:
- technical: programming languages, ML algorithms, frameworks (Python, XGBoost, PyTorch)
- domain: industry-specific knowledge (risk modeling, AML, fraud detection)
- soft: leadership, communication, stakeholder management
- tool: platforms and tools (AWS, Docker, Git, JIRA)
- certification: certifications treated as skills (AWS Certified, PMP)

Rules for proficiency:
- expert: primary skill, used extensively, led projects with it
- advanced: significant experience, used in multiple projects
- intermediate: working knowledge, used in some projects
- beginner: mentioned or basic exposure

Return ONLY valid JSON. No markdown fences. No commentary."""

PARSE_USER = """\
Parse this resume and return the structured JSON:

--- RESUME ---
{resume_text}
"""


KEYWORDS_SYSTEM = """\
You are a keyword extraction specialist for resume/job matching systems.
Extract ALL matchable keywords from the resume, categorized precisely.

Return a JSON object:
{{
  "technical_skills": ["Python", "XGBoost", "LangGraph", "RAG", ...],
  "domain_keywords": ["AML", "risk modeling", "fraud detection", "KYC", ...],
  "methodologies": ["Agile", "MLOps", "CI/CD", "A/B testing", ...],
  "soft_skills": ["leadership", "stakeholder management", ...],
  "job_titles": ["Data Scientist", "ML Engineer", "Lead DS", ...],
  "certifications": ["AWS Certified", "Google Cloud Professional", ...],
  "tools_platforms": ["AWS", "Databricks", "Docker", "Kubernetes", ...]
}}

Rules:
- Include EVERY keyword that could match a job description
- Include variations: "ML" and "Machine Learning", "NLP" and "Natural Language Processing"
- Include specific model names, library names, cloud services
- Include acronyms AND full forms where applicable
- Do NOT include generic words that won't help matching
- De-duplicate within each category

Return ONLY valid JSON. No markdown fences."""

KEYWORDS_USER = """\
Extract all matchable keywords from this resume:

--- RESUME ---
{resume_text}
"""


SUMMARY_SYSTEM = """\
You are a career coach writing compelling professional summaries.
Given a parsed resume profile, generate:

{{
  "elevator_pitch": "2-3 crisp sentences that a recruiter reads in 10 seconds. 
    Must mention: years of experience, strongest domain, 2-3 top skills, 
    and what they bring to a team. No fluff.",
  
  "professional_summary": "4-6 sentences. Covers: who they are, what they do best, 
    key technical strengths, domain expertise, leadership/impact, 
    and what they're looking for next.",
  
  "experience_narrative": "3-5 sentences telling the career progression story. 
    Where they started, how they grew, what they built, where they are now. 
    Should feel like a story, not a list.",
  
  "strongest_selling_points": [
    "Point 1: specific and quantified if possible",
    "Point 2: unique combination of skills",
    "Point 3: domain depth",
    "Point 4: leadership or impact",
    "Point 5: emerging tech expertise"
  ]
}}

Rules:
- Be specific. "8+ years in data science with deep banking domain expertise" > "experienced professional"
- Reference actual technologies and projects from the profile
- Selling points should be things that differentiate THIS candidate
- Write for Indian tech job market context if applicable
- No buzzword fluff. Every sentence should carry information.

Return ONLY valid JSON. No markdown fences."""

SUMMARY_USER = """\
Generate summaries for this candidate profile:

--- PROFILE ---
{profile_json}
"""


# ══════════════════════════════════════════════════════════════════════════
# ANALYZER
# ══════════════════════════════════════════════════════════════════════════

def _call_llm(system: str, user: str, variables: dict, provider: Optional[str] = None) -> dict:
    """Make an LLM call using OpenAI client and parse JSON response."""
    # Initialize OpenAI client for Euri
    api_key = os.getenv("EURI_API_KEY")
    if not api_key:
        raise ValueError("EURI_API_KEY environment variable not set")
    
    client = OpenAI(
        api_key=api_key,
        base_url="https://api.euron.one/api/v1/euri",
    )
    
    # Format the user message with variables
    user_message = user.format(**variables)
    
    # Call the API with explicit max_tokens=4096
    response = client.chat.completions.create(
        model="gpt-4.1-nano",
        messages=[
            {"role": "system", "content": system},
            {"role": "user", "content": user_message},
        ],
        temperature=0,
        max_tokens=4096,
    )
    
    content = response.choices[0].message.content.strip()
    
    # Strip markdown fences if present
    if content.startswith("```"):
        content = content.split("\n", 1)[1].rsplit("```", 1)[0].strip()
    
    try:
        return json.loads(content)
    except json.JSONDecodeError as e:
        logger.error("LLM returned invalid JSON:\n%s", content[:500])
        raise ValueError(f"LLM JSON parse error: {e}") from e



def parse_resume(resume_text: str, provider: Optional[str] = None) -> dict:
    """Stage 1: Extract structured data from resume text."""
    logger.info("Stage 1/3: Parsing resume structure...")
    return _call_llm(PARSE_SYSTEM, PARSE_USER, {"resume_text": resume_text}, provider)


def extract_keywords(resume_text: str, provider: Optional[str] = None) -> ExtractedKeywords:
    """Stage 2: Extract all matchable keywords."""
    logger.info("Stage 2/3: Extracting keywords...")
    data = _call_llm(KEYWORDS_SYSTEM, KEYWORDS_USER, {"resume_text": resume_text}, provider)
    return ExtractedKeywords(**data)


def generate_summary(profile_dict: dict, provider: Optional[str] = None) -> ResumeSummary:
    """Stage 3: Generate professional summaries from parsed profile."""
    logger.info("Stage 3/3: Generating summaries...")
    # Send a trimmed version to avoid token waste
    trimmed = {
        "name": profile_dict.get("name"),
        "total_experience_years": profile_dict.get("total_experience_years"),
        "current_role": profile_dict.get("current_role"),
        "current_company": profile_dict.get("current_company"),
        "work_experience": profile_dict.get("work_experience", []),
        "skills": profile_dict.get("skills", []),
        "projects": profile_dict.get("projects", []),
        "education": profile_dict.get("education", []),
        "certifications": profile_dict.get("certifications", []),
        "target_roles": profile_dict.get("target_roles", []),
        "preferred_domains": profile_dict.get("preferred_domains", []),
        "seniority_level": profile_dict.get("seniority_level"),
        "career_trajectory": profile_dict.get("career_trajectory"),
    }
    profile_json = json.dumps(trimmed, indent=2, default=str)
    data = _call_llm(SUMMARY_SYSTEM, SUMMARY_USER, {"profile_json": profile_json}, provider)
    return ResumeSummary(**data)


def analyze_resume(resume_text: str, provider: Optional[str] = None) -> ResumeProfile:
    """
    Full pipeline: parse → keywords → summarize → ResumeProfile.

    Args:
        resume_text: Raw text extracted from the PDF.
        provider: Override the active LLM provider.

    Returns:
        Complete ResumeProfile with all fields populated.
    """
    # Stage 1: Parse structure
    parsed = parse_resume(resume_text, provider)

    # Stage 2: Extract keywords
    keywords = extract_keywords(resume_text, provider)
    parsed["keywords"] = keywords.model_dump()

    # Stage 3: Generate summaries
    summary = generate_summary(parsed, provider)
    parsed["summary"] = summary.model_dump()

    # Validate through Pydantic
    profile = ResumeProfile(**parsed)

    logger.info(
        "✓ Analysis complete: %s | %d skills | %d keywords | %d projects",
        profile.name,
        len(profile.skills),
        len(keywords.technical_skills) + len(keywords.domain_keywords),
        len(profile.projects),
    )

    return profile
