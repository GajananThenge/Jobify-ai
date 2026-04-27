"""
Job Scout — Fetches job listings from multiple sources.

Approach: Uses web search + RSS feeds instead of direct scraping
to avoid account bans. Also supports manual JD input via JSON.

Sources:
  - Google Jobs (via SerpAPI or web search)
  - Naukri RSS feeds
  - LinkedIn (via Google search indexed listings)
  - Manual JSON file
"""

import json
import hashlib
import logging
import re
from datetime import datetime
from pathlib import Path
from typing import Optional

import requests

from schemas import JobDescription

logger = logging.getLogger(__name__)


# ══════════════════════════════════════════════════════════════════════════
# Manual JD Loader
# ══════════════════════════════════════════════════════════════════════════

def load_manual_jobs(path: str | Path = "jobs_input.json") -> list[JobDescription]:
    """
    Load manually added job descriptions from a JSON file.

    Expected format:
    [
      {
        "title": "Senior Data Scientist",
        "company": "Barclays",
        "location": "Pune",
        "description": "Full JD text...",
        "skills_required": ["Python", "ML", "RAG"],
        "url": "https://..."
      },
      ...
    ]
    """
    path = Path(path)
    if not path.exists():
        logger.warning("No manual jobs file found at %s", path)
        return []

    with open(path, encoding="utf-8") as f:
        data = json.load(f)

    jobs = []
    for i, item in enumerate(data):
        if not item.get("id"):
            item["id"] = _generate_id(item.get("title", ""), item.get("company", ""))
        item["source"] = item.get("source", "manual")
        jobs.append(JobDescription(**item))

    logger.info("Loaded %d manual jobs from %s", len(jobs), path)
    return jobs


# ══════════════════════════════════════════════════════════════════════════
# Google Search-based Scraper (no API key needed)
# ══════════════════════════════════════════════════════════════════════════

def search_google_jobs(
    queries: list[str],
    num_results: int = 10,
) -> list[JobDescription]:
    """
    Search for jobs using Google search results.
    Targets job listings indexed on Naukri, LinkedIn, Indeed, etc.

    NOTE: For production use, consider SerpAPI ($50/mo) for reliable results.
    This free approach may hit rate limits.
    """
    jobs = []
    seen_urls = set()

    for query in queries:
        try:
            # Use Google's custom search or fallback
            search_query = f"{query} site:naukri.com OR site:linkedin.com/jobs OR site:indeed.com"
            results = _google_search(search_query, num_results)

            for r in results:
                if r["url"] in seen_urls:
                    continue
                seen_urls.add(r["url"])

                job = JobDescription(
                    id=_generate_id(r.get("title", ""), query),
                    title=_clean_title(r.get("title", "")),
                    company=_extract_company(r.get("title", ""), r.get("snippet", "")),
                    location=_extract_location(r.get("snippet", "")),
                    description=r.get("snippet", ""),
                    source=_detect_source(r["url"]),
                    url=r["url"],
                    posted_date=r.get("date", ""),
                )
                jobs.append(job)

        except Exception as e:
            logger.error("Search failed for query '%s': %s", query, e)

    logger.info("Found %d jobs from Google search across %d queries", len(jobs), len(queries))
    return jobs


def _google_search(query: str, num_results: int = 10) -> list[dict]:
    """
    Simple Google search using requests.
    Returns list of {title, url, snippet, date}.

    For production: Replace with SerpAPI, ScraperAPI, or Serper.dev
    """
    headers = {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"
    }

    try:
        resp = requests.get(
            "https://www.google.com/search",
            params={"q": query, "num": num_results},
            headers=headers,
            timeout=10,
        )
        resp.raise_for_status()

        # Basic parsing — for production use a proper search API
        results = []
        # This is a placeholder — real implementation needs HTML parsing
        # or a search API like SerpAPI/Serper
        logger.warning(
            "Direct Google search requires HTML parsing. "
            "For reliable results, set up SerpAPI or use the manual JSON input."
        )
        return results

    except Exception as e:
        logger.error("Google search error: %s", e)
        return []


# ══════════════════════════════════════════════════════════════════════════
# Naukri RSS Feed
# ══════════════════════════════════════════════════════════════════════════

def search_naukri_rss(
    keywords: list[str],
    location: str = "pune",
    experience: int = 10,
) -> list[JobDescription]:
    """
    Fetch jobs from Naukri's RSS feed.

    Naukri exposes RSS at:
    https://www.naukri.com/jobapi/v3/search?noOfResults=20&urlType=search_by_keyword&searchType=adv&keyword={kw}&location={loc}
    """
    jobs = []
    seen = set()

    for kw in keywords:
        try:
            url = (
                f"https://www.naukri.com/jobapi/v3/search"
                f"?noOfResults=20&urlType=search_by_keyword"
                f"&searchType=adv&keyword={kw.replace(' ', '%20')}"
                f"&location={location}&experience={experience}"
            )

            headers = {
                "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)",
                "Accept": "application/json",
                "appid": "109",
                "systemid": "Naukri",
            }

            resp = requests.get(url, headers=headers, timeout=15)

            if resp.status_code != 200:
                logger.warning("Naukri API returned %d for '%s'", resp.status_code, kw)
                continue

            data = resp.json()
            job_list = data.get("jobDetails", [])

            for item in job_list:
                jid = item.get("jobId", "")
                if jid in seen:
                    continue
                seen.add(jid)

                job = JobDescription(
                    id=f"naukri-{jid}",
                    title=item.get("title", ""),
                    company=item.get("companyName", ""),
                    location=item.get("placeholders", [{}])[0].get("label", ""),
                    description=_clean_html(item.get("jobDescription", "")),
                    skills_required=item.get("tagsAndSkills", "").split(","),
                    experience_min=_safe_float(item.get("minimumExperience")),
                    experience_max=_safe_float(item.get("maximumExperience")),
                    source="naukri",
                    url=item.get("jdURL", ""),
                    posted_date=item.get("footerPlaceholderLabel", ""),
                )
                jobs.append(job)

        except Exception as e:
            logger.error("Naukri fetch failed for '%s': %s", kw, e)

    logger.info("Found %d jobs from Naukri for %d keyword searches", len(jobs), len(keywords))
    return jobs


# ══════════════════════════════════════════════════════════════════════════
# Combined Scout
# ══════════════════════════════════════════════════════════════════════════

def scout_jobs(
    search_queries: list[str],
    manual_jobs_path: str = "jobs_input.json",
    location: str = "pune",
    experience: int = 10,
    use_naukri: bool = True,
    use_google: bool = False,
) -> list[JobDescription]:
    """
    Fetch jobs from all enabled sources + manual input.

    Args:
        search_queries: Keywords to search (e.g. ["senior data scientist LLM banking"])
        manual_jobs_path: Path to manual JD JSON file.
        location: Target location for job portals.
        experience: Years of experience for filtering.
        use_naukri: Enable Naukri RSS feed.
        use_google: Enable Google search (needs SerpAPI for reliability).
    """
    all_jobs = []

    # Manual jobs always loaded
    manual = load_manual_jobs(manual_jobs_path)
    all_jobs.extend(manual)

    # Naukri
    if use_naukri:
        naukri_jobs = search_naukri_rss(search_queries, location, experience)
        all_jobs.extend(naukri_jobs)

    # Google
    if use_google:
        google_jobs = search_google_jobs(search_queries)
        all_jobs.extend(google_jobs)

    # Deduplicate by title+company
    deduped = _deduplicate(all_jobs)
    logger.info("Total: %d jobs (%d after dedup)", len(all_jobs), len(deduped))

    return deduped


# ══════════════════════════════════════════════════════════════════════════
# Helpers
# ══════════════════════════════════════════════════════════════════════════

def _generate_id(*parts: str) -> str:
    raw = "-".join(parts).lower().strip()
    return hashlib.md5(raw.encode()).hexdigest()[:12]


def _clean_title(title: str) -> str:
    # Remove "- Company Name" suffix common in search results
    title = re.split(r"\s*[-|–]\s*(?:Naukri|LinkedIn|Indeed)", title, flags=re.IGNORECASE)[0]
    return title.strip()


def _extract_company(title: str, snippet: str) -> str:
    # Try to find company from "at Company" or "- Company" patterns
    match = re.search(r"(?:at|@|-|–)\s+([A-Z][A-Za-z\s&.]+)", title)
    if match:
        return match.group(1).strip()
    return ""


def _extract_location(text: str) -> str:
    indian_cities = [
        "pune", "mumbai", "bangalore", "bengaluru", "hyderabad",
        "chennai", "delhi", "noida", "gurgaon", "kolkata", "remote",
    ]
    text_lower = text.lower()
    found = [c.title() for c in indian_cities if c in text_lower]
    return ", ".join(found) if found else ""


def _detect_source(url: str) -> str:
    if "naukri.com" in url:
        return "naukri"
    elif "linkedin.com" in url:
        return "linkedin"
    elif "indeed.com" in url:
        return "indeed"
    return "web"


def _clean_html(text: str) -> str:
    return re.sub(r"<[^>]+>", " ", text).strip()


def _safe_float(val) -> Optional[float]:
    try:
        return float(val) if val else None
    except (ValueError, TypeError):
        return None


def _deduplicate(jobs: list[JobDescription]) -> list[JobDescription]:
    seen = set()
    unique = []
    for job in jobs:
        key = f"{job.title.lower().strip()}|{job.company.lower().strip()}"
        if key not in seen:
            seen.add(key)
            unique.append(job)
    return unique


# ── Save scraped jobs ──────────────────────────────────────────────────────

def save_jobs(jobs: list[JobDescription], path: str = "output/scraped_jobs.json"):
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    data = [j.model_dump() for j in jobs]
    out.write_text(json.dumps(data, indent=2, default=str), encoding="utf-8")
    logger.info("Saved %d jobs to %s", len(jobs), out)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    queries = [
        "senior data scientist LLM",
        "data scientist RAG agentic AI",
        "ML engineer banking",
        "GenAI data scientist",
    ]

    jobs = scout_jobs(queries, location="pune", use_naukri=True, use_google=False)
    save_jobs(jobs)

    for j in jobs[:5]:
        print(f"  {j.title} @ {j.company} [{j.source}]")
