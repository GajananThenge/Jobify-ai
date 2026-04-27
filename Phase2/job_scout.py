"""
Job Scout — Fetches real-time job listings from Naukri or Google via SerpAPI.

Scrapes Naukri's public listing pages (HTML) with 3 fallback parsers:
  1. HTML job cards (CSS selectors)
  2. JSON-LD structured data (<script type="application/ld+json">)
  3. __NEXT_DATA__ embedded JSON (Next.js)

Alternatively, uses SerpAPI to search Google for Naukri jobs and scrapes individual pages.

Usage:
    python job_scout.py                           # default queries, pune, Naukri
    python job_scout.py --location bangalore
    python job_scout.py --profile path/to/profile.json
    python job_scout.py --serper                   # use SerpAPI

Requires: pip install beautifulsoup4 requests
For SerpAPI: Set SERPAPI_KEY in .env
"""

import json
import hashlib
import logging
import os
import re
import time
from pathlib import Path
from typing import Optional
from urllib.parse import quote_plus

import requests
from bs4 import BeautifulSoup
from dotenv import load_dotenv
from pydantic import BaseModel, Field

# Load environment variables
load_dotenv()

logger = logging.getLogger(__name__)


# ── Job Schema ─────────────────────────────────────────────────────────────

class JobDescription(BaseModel):
    id: str = ""
    title: str = ""
    company: str = ""
    location: str = ""
    description: str = ""
    skills_required: list[str] = Field(default_factory=list)
    skills_preferred: list[str] = Field(default_factory=list)
    experience_min: Optional[float] = None
    experience_max: Optional[float] = None
    ctc_min_lpa: Optional[float] = None
    ctc_max_lpa: Optional[float] = None
    domain: str = ""
    source: str = ""
    url: str = ""
    posted_date: str = ""


# ══════════════════════════════════════════════════════════════════════════
# Naukri HTML Scraper
# ══════════════════════════════════════════════════════════════════════════

HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/125.0.0.0 Safari/537.36",
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,image/webp,*/*;q=0.8",
    "Accept-Language": "en-US,en;q=0.9",
    "Connection": "keep-alive",
}


def search_naukri(keyword: str, location: str = "pune", experience: int = 10) -> list[JobDescription]:
    """Scrape Naukri listing page for a keyword+location combo."""
    kw_slug = keyword.lower().strip().replace(" ", "-")
    loc_slug = location.lower().strip().replace(" ", "-")
    url = f"https://www.naukri.com/{kw_slug}-jobs-in-{loc_slug}?experience={experience}"

    logger.info("  Fetching: %s", url)

    try:
        resp = requests.get(url, headers=HEADERS, timeout=15)
        if resp.status_code != 200:
            logger.warning("  Naukri returned %d for '%s'", resp.status_code, keyword)
            return []

        soup = BeautifulSoup(resp.text, "html.parser")

        # Try 3 methods in order
        jobs = _parse_job_cards(soup)
        if not jobs:
            jobs = _parse_script_json(soup)
        if not jobs:
            jobs = _parse_nextdata(soup)

        logger.info("  '%s' in %s -> %d jobs", keyword, location, len(jobs))
        return jobs

    except requests.exceptions.Timeout:
        logger.error("  Timeout for '%s'", keyword)
        return []
    except Exception as e:
        logger.error("  Failed for '%s': %s", keyword, e)
        return []


def search_serper(keyword: str, location: str = "pune", experience: int = 10) -> list[JobDescription]:
    """Search Google via Serper.dev API for Naukri jobs."""
    api_key = os.getenv("SERPAPI_KEY")  # Note: using SERPAPI_KEY for Serper.dev
    if not api_key:
        logger.error("SERPAPI_KEY not set in environment")
        return []

    query = f"site:naukri.com {keyword} jobs in {location} {experience} years experience"
    url = "https://google.serper.dev/search"
    payload = {"q": query, "num": 10}
    headers = {"X-API-KEY": api_key, "Content-Type": "application/json"}

    try:
        resp = requests.post(url, json=payload, headers=headers, timeout=15)
        if resp.status_code != 200:
            logger.error("Serper.dev API error: %s", resp.text)
            return []

        data = resp.json()
        jobs = []

        for result in data.get("organic", []):
            title = result.get("title", "")
            link = result.get("link", "")
            snippet = result.get("snippet", "")

            if "naukri.com" in link and "/job/" in link:
                # Scrape the job page for full details
                job = scrape_job_page(link)
                if job:
                    jobs.append(job)
                else:
                    # Fallback: create basic job from search result
                    job = JobDescription(
                        id=_gen_id(title, ""),
                        title=title,
                        url=link,
                        description=snippet,
                        location=location,
                        source="serper"
                    )
                    jobs.append(job)

        logger.info("  '%s' via Serper.dev -> %d jobs", keyword, len(jobs))
        return jobs

    except Exception as e:
        logger.error("  Serper.dev failed for '%s': %s", keyword, e)
        return []


def scrape_job_page(url: str) -> Optional[JobDescription]:
    """Scrape a single Naukri job page for details."""
    try:
        resp = requests.get(url, headers=HEADERS, timeout=10)
        if resp.status_code != 200:
            return None

        soup = BeautifulSoup(resp.text, "html.parser")

        # Extract title
        title_el = soup.select_one("h1.job-title, h1[class*='title']")
        title = title_el.get_text(strip=True) if title_el else ""

        # Extract company
        comp_el = soup.select_one("a.company-name, span.company-name")
        company = comp_el.get_text(strip=True) if comp_el else ""

        # Extract location
        loc_el = soup.select_one("span.location, span.loc")
        location = loc_el.get_text(strip=True) if loc_el else ""

        # Extract description
        desc_el = soup.select_one("div.job-description, div[class*='description']")
        description = desc_el.get_text(strip=True) if desc_el else ""

        # Extract skills
        skills = []
        skill_els = soup.select("span.skill, a.skill")
        for s in skill_els:
            skills.append(s.get_text(strip=True))

        # Extract experience
        exp_text = ""
        exp_el = soup.select_one("span.exp, span.experience")
        if exp_el:
            exp_text = exp_el.get_text(strip=True)
        exp_min, exp_max = _parse_experience(exp_text)

        if title and company:
            return JobDescription(
                id=_gen_id(title, company),
                title=title,
                company=company,
                location=location,
                description=description,
                skills_required=skills,
                experience_min=exp_min,
                experience_max=exp_max,
                url=url,
                source="naukri_page"
            )
        return None

    except Exception as e:
        logger.error("  Failed to scrape %s: %s", url, e)
        return None


# ── Parser 1: HTML job cards ──────────────────────────────────────────────

def _parse_job_cards(soup) -> list[JobDescription]:
    """Parse job data from Naukri's HTML job card elements."""
    jobs = []
    # Try multiple selectors (Naukri changes class names)
    cards = (
        soup.select("div.srp-jobtuple-wrapper") or
        soup.select("article.jobTuple") or
        soup.select("div[class*='jobTuple']") or
        soup.select("div[data-job-id]")
    )

    for card in cards:
        try:
            title_el = card.select_one("a.title, a[class*='title'], h2 a, a.jobTitle")
            title = title_el.get_text(strip=True) if title_el else ""
            href = title_el.get("href", "") if title_el else ""
            if not title:
                continue

            comp_el = card.select_one("a.comp-name, span.comp-name, a[class*='companyName'], span[class*='comp']")
            company = comp_el.get_text(strip=True) if comp_el else ""

            loc_el = card.select_one("span.loc, span[class*='location'], li.location")
            loc = loc_el.get_text(strip=True) if loc_el else ""

            exp_el = card.select_one("span.exp, span[class*='experience'], li.experience")
            exp_min, exp_max = _parse_experience(exp_el.get_text(strip=True) if exp_el else "")

            sal_el = card.select_one("span.sal, span[class*='salary'], li.salary")
            ctc_min, ctc_max = _parse_salary(sal_el.get_text(strip=True) if sal_el else "")

            skill_els = card.select("li.tag, span.tag, a.skill")
            skills = [s.get_text(strip=True) for s in skill_els if s.get_text(strip=True)]
            if not skills:
                sc = card.select_one("ul.tags-gt, div[class*='skill']")
                if sc:
                    skills = [s.get_text(strip=True) for s in sc.find_all(["li", "span", "a"])]

            desc_el = card.select_one("div.job-desc, span[class*='desc']")
            desc = desc_el.get_text(strip=True) if desc_el else ""

            date_el = card.select_one("span.date, span[class*='days']")
            posted = date_el.get_text(strip=True) if date_el else ""

            if href and not href.startswith("http"):
                href = f"https://www.naukri.com{href}"

            jobs.append(JobDescription(
                id=f"naukri-{_gen_id(title, company)}",
                title=title, company=company, location=loc,
                description=desc, skills_required=skills[:10],
                experience_min=exp_min, experience_max=exp_max,
                ctc_min_lpa=ctc_min, ctc_max_lpa=ctc_max,
                source="naukri", url=href, posted_date=posted,
            ))
        except Exception as e:
            logger.debug("Card parse error: %s", e)

    return jobs


# ── Parser 2: JSON-LD ─────────────────────────────────────────────────────

def _parse_script_json(soup) -> list[JobDescription]:
    """Parse from <script type='application/ld+json'> tags."""
    jobs = []
    for script in soup.find_all("script", type="application/ld+json"):
        try:
            data = json.loads(script.string)
            items = []
            if isinstance(data, dict) and data.get("@type") == "ItemList":
                items = data.get("itemListElement", [])
            elif isinstance(data, list):
                items = data

            for item in items:
                jd = item.get("item", item) if isinstance(item, dict) else {}
                if jd.get("@type") != "JobPosting":
                    continue

                title = jd.get("title", "")
                org = jd.get("hiringOrganization", {})
                company = org.get("name", "") if isinstance(org, dict) else ""
                loc_obj = jd.get("jobLocation", {})
                addr = loc_obj.get("address", {}) if isinstance(loc_obj, dict) else {}
                loc = addr.get("addressLocality", "") if isinstance(addr, dict) else ""
                desc = re.sub(r"<[^>]+>", " ", jd.get("description", "")).strip()[:500]

                if title:
                    jobs.append(JobDescription(
                        id=f"naukri-{_gen_id(title, company)}",
                        title=title, company=company, location=loc,
                        description=desc, source="naukri",
                        url=jd.get("url", ""),
                        posted_date=jd.get("datePosted", ""),
                    ))
        except (json.JSONDecodeError, TypeError):
            continue
    return jobs


# ── Parser 3: __NEXT_DATA__ ───────────────────────────────────────────────

def _parse_nextdata(soup) -> list[JobDescription]:
    """Parse from Next.js embedded __NEXT_DATA__."""
    jobs = []
    script = soup.find("script", id="__NEXT_DATA__")
    if not script or not script.string:
        return jobs

    try:
        data = json.loads(script.string)
        props = data.get("props", {}).get("pageProps", {})

        # Naukri uses different keys — try several
        job_list = (
            props.get("initialJobs", []) or
            props.get("jobDetails", []) or
            props.get("jobs", [])
        )

        for item in job_list:
            title = item.get("title", "")
            company = item.get("companyName", "")
            if not title:
                continue

            placeholders = item.get("placeholders", [])
            loc, exp_text, sal_text = "", "", ""
            for ph in placeholders:
                pt = ph.get("type", "")
                lb = ph.get("label", "")
                if pt == "location": loc = lb
                elif pt == "experience": exp_text = lb
                elif pt == "salary": sal_text = lb

            exp_min, exp_max = _parse_experience(exp_text)
            ctc_min, ctc_max = _parse_salary(sal_text)

            tags = item.get("tagsAndSkills", "")
            skills = [s.strip() for s in tags.split(",") if s.strip()] if tags else []

            desc = re.sub(r"<[^>]+>", " ", item.get("jobDescription", "")).strip()[:500]

            url = item.get("jdURL", "")
            if url and not url.startswith("http"):
                url = f"https://www.naukri.com{url}"

            jobs.append(JobDescription(
                id=f"naukri-{item.get('jobId', _gen_id(title, company))}",
                title=title, company=company, location=loc,
                description=desc, skills_required=skills[:10],
                experience_min=exp_min, experience_max=exp_max,
                ctc_min_lpa=ctc_min, ctc_max_lpa=ctc_max,
                source="naukri", url=url,
                posted_date=item.get("footerPlaceholderLabel", ""),
            ))

    except (json.JSONDecodeError, TypeError, KeyError) as e:
        logger.debug("__NEXT_DATA__ parse error: %s", e)

    return jobs


# ══════════════════════════════════════════════════════════════════════════
# Manual Jobs + Scout
# ══════════════════════════════════════════════════════════════════════════

def load_manual_jobs(path: str | Path = "jobs_input.json") -> list[JobDescription]:
    path = Path(path)
    if not path.exists():
        return []
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    jobs = []
    for item in data:
        if not item.get("id"):
            item["id"] = _gen_id(item.get("title", ""), item.get("company", ""))
        item["source"] = item.get("source", "manual")
        jobs.append(JobDescription(**item))
    logger.info("Loaded %d manual jobs", len(jobs))
    return jobs


def scout_jobs(
    search_queries: list[str],
    manual_jobs_path: str = "jobs_input.json",
    location: str = "pune",
    experience: int = 10,
    use_naukri: bool = True,
    use_serper: bool = False,
    throttle_seconds: float = 3.0,
) -> list[JobDescription]:
    all_jobs = load_manual_jobs(manual_jobs_path)

    if use_naukri:
        logger.info("Searching Naukri for %d queries in %s...", len(search_queries), location)
        for i, q in enumerate(search_queries):
            all_jobs.extend(search_naukri(q, location, experience))
            if i < len(search_queries) - 1:
                time.sleep(throttle_seconds)

    if use_serper:
        logger.info("Searching Google via Serper for %d queries in %s...", len(search_queries), location)
        for i, q in enumerate(search_queries):
            all_jobs.extend(search_serper(q, location, experience))
            if i < len(search_queries) - 1:
                time.sleep(throttle_seconds)

    deduped = _deduplicate(all_jobs)
    logger.info("Total: %d jobs (%d after dedup)", len(all_jobs), len(deduped))
    return deduped


def generate_search_queries(profile: dict) -> list[str]:
    queries = []
    for role in profile.get("target_roles", []):
        queries.append(role)
    for domain in profile.get("preferred_domains", []):
        queries.append(f"data scientist {domain}")
    kw = profile.get("keywords", {})
    for skill in ["LLM", "RAG", "agentic AI", "GenAI", "NLP"]:
        if skill.lower() in [s.lower() for s in kw.get("technical_skills", [])]:
            queries.append(f"data scientist {skill}")
    for d in ["senior data scientist", "ML engineer"]:
        if d.lower() not in [q.lower() for q in queries]:
            queries.append(d)
    seen = set()
    return [q for q in queries if q.lower() not in seen and not seen.add(q.lower())][:10]


def save_jobs(jobs: list[JobDescription], path: str = "output/scraped_jobs.json"):
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps([j.model_dump() for j in jobs], indent=2, ensure_ascii=False), encoding="utf-8")
    logger.info("Saved %d jobs to %s", len(jobs), out)


# ══════════════════════════════════════════════════════════════════════════
# Helpers
# ══════════════════════════════════════════════════════════════════════════

def _gen_id(*parts): return hashlib.md5("-".join(parts).lower().encode()).hexdigest()[:12]

def _parse_experience(t):
    if not t: return None, None
    m = re.search(r"(\d+)\s*[-\u2013to]+\s*(\d+)", t)
    if m: return float(m.group(1)), float(m.group(2))
    m = re.search(r"(\d+)", t)
    return (float(m.group(1)), None) if m else (None, None)

def _parse_salary(t):
    if not t: return None, None
    m = re.search(r"(\d+(?:\.\d+)?)\s*[-\u2013to]+\s*(\d+(?:\.\d+)?)\s*(?:lacs?|lpa|lakhs?)", t, re.I)
    if m: return float(m.group(1)), float(m.group(2))
    m = re.search(r"(\d+(?:\.\d+)?)\s*(?:lacs?|lpa|lakhs?)", t, re.I)
    return (float(m.group(1)), None) if m else (None, None)

def _deduplicate(jobs):
    seen = set()
    return [j for j in jobs if j.title and f"{j.title.lower()}|{j.company.lower()}" not in seen and not seen.add(f"{j.title.lower()}|{j.company.lower()}")]


# ══════════════════════════════════════════════════════════════════════════
# CLI
# ══════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    import argparse, sys
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)-7s | %(message)s", datefmt="%H:%M:%S")
    try: sys.stdout.reconfigure(encoding='utf-8', errors='replace')
    except: pass

    ap = argparse.ArgumentParser()
    ap.add_argument("--location", "-l", default="pune")
    ap.add_argument("--experience", "-e", type=int, default=10)
    ap.add_argument("--profile", "-p", default=None)
    ap.add_argument("--serper", "-s", action="store_true", help="Use Serper API instead of direct Naukri scraping")
    args = ap.parse_args()

    if args.profile:
        profile = json.loads(Path(args.profile).read_text(encoding="utf-8"))
        queries = generate_search_queries(profile)
    else:
        queries = ["senior data scientist", "data scientist LLM", "data scientist GenAI",
                    "data scientist RAG", "ML engineer", "data scientist NLP"]

    jobs = scout_jobs(queries, location=args.location, experience=args.experience, use_naukri=not args.serper, use_serper=args.serper, throttle_seconds=3.0)
    save_jobs(jobs)

    print(f"\n{'='*70}\n  Found {len(jobs)} unique jobs\n{'='*70}\n")
    for j in jobs[:20]:
        skills = ", ".join(j.skills_required[:5])
        print(f"  {j.title[:45]:45s} | {j.company[:20]:20s}")
        if skills: print(f"  {'':45s}   {skills}")
        print()
