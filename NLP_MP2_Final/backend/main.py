"""
FastAPI backend service for the Streamlit Job Finder UI.

Features:
    * Aggregate live job postings from free web APIs plus optional local scrapes
    * Run NER to extract job titles, skills, and locations
    * Provide search + aggregation endpoints consumed by the frontend
    * Generate Harvard-style resumes and tailored cover letters via Qwen3:30B on Ollama
"""

from __future__ import annotations

import csv
import hashlib
import json
import logging
import os
import re
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import UTC, datetime
from functools import lru_cache
from html import unescape
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Set, Tuple

import httpx
from fastapi import Depends, FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field, ConfigDict

try:
    import spacy
    from spacy.matcher import PhraseMatcher
except ImportError as exc:  # pragma: no cover - import guard
    raise ImportError(
        "Install spaCy + English model first:\n"
        "  pip install spacy\n"
        "  python -m spacy download en_core_web_md"
    ) from exc

LOGGER = logging.getLogger("job_backend")
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")


# -----------------------------
# Configuration & constants
# -----------------------------
SCRAPED_DIR = Path(os.getenv("SCRAPED_DIR", "data/scraped_jobs"))
DATASET_PATH = Path(os.getenv("JOB_DATASET_PATH", "data/job_postings.csv"))
MAX_JOBS = int(os.getenv("JOB_CACHE_MAX") or os.getenv("JOB_DATASET_MAX", "100"))
OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "qwen3:30b")
SPACY_MODEL = os.getenv("SPACY_MODEL", "en_core_web_md")
JOB_API_TIMEOUT = float(os.getenv("JOB_API_TIMEOUT", "20"))
ARBEITNOW_LIMIT = int(os.getenv("ARBEITNOW_LIMIT", "150"))
THE_MUSE_PAGES = int(os.getenv("THE_MUSE_PAGES", "3"))
# Default context size for Qwen; can be overridden via OLLAMA_CONTEXT env var.
# 8192 is ample for our prompts and much faster than a 65k context window.
OLLAMA_CONTEXT = int(os.getenv("OLLAMA_CONTEXT", "8192"))
PROMPT_DESCRIPTION_CHARS = int(os.getenv("PROMPT_DESCRIPTION_CHARS", "1200"))
PROMPT_SUMMARY_CHARS = int(os.getenv("PROMPT_SUMMARY_CHARS", "600"))
PROMPT_JOB_REQUIREMENTS = int(os.getenv("PROMPT_JOB_REQUIREMENTS", "8"))
PROMPT_PROFILE_ITEMS = int(os.getenv("PROMPT_PROFILE_ITEMS", "10"))
PROMPT_ITEM_CHARS = int(os.getenv("PROMPT_ITEM_CHARS", "180"))
SEARCH_TEXT_MAX_CHARS = int(os.getenv("JOB_SEARCH_TEXT_CHARS", "4000"))

# Base project directory (one level up from backend/)
BASE_DIR = Path(__file__).resolve().parent.parent

# Harvard-style resume / cover-letter resources
HARVARD_RESUME_PDF = BASE_DIR / os.getenv("HARVARD_RESUME_PDF", "College.pdf")
HARVARD_RESUME_DOCX = BASE_DIR / os.getenv("HARVARD_RESUME_DOCX", "2025.docx")
HARVARD_RESUME_XML = BASE_DIR / os.getenv("HARVARD_RESUME_XML", "2025.xml")
HARVARD_STYLE_MAX_CHARS = int(os.getenv("HARVARD_STYLE_MAX_CHARS", "6000"))


# Reasonable defaults to seed the skill matcher if job entries omit skills
DEFAULT_SKILLS = [
    "python",
    "pytorch",
    "tensorflow",
    "scikit-learn",
    "mlops",
    "data engineering",
    "sql",
    "react",
    "node.js",
    "aws",
    "azure",
    "gcp",
    "power bi",
    "tableau",
    "spark",
    "airflow",
    "docker",
    "kubernetes",
    "pandas",
    "numpy",
    "business intelligence",
]

TITLE_TERMS = [
    "engineer",
    "developer",
    "scientist",
    "analyst",
    "consultant",
    "manager",
    "designer",
    "specialist",
    "architect",
    "lead",
    "director",
    "intern",
    "researcher",
]

# Built-in offline-friendly sample data so the UI remains functional when
# networked sources or local datasets are unavailable.
OFFLINE_SAMPLE_JOBS: List[Dict[str, Any]] = [
    {
        "id": "offline-ml-engineer",
        "title": "Machine Learning Engineer",
        "company": "Acme AI Labs",
        "location": "Remote - US",
        "workplace_type": "Remote",
        "job_type": "Full-time",
        "salary": "$150k - $180k",
        "description": (
            "Own ML model training and deployment for a recommendation platform. "
            "Partner with product to iterate quickly and measure impact."
        ),
        "requirements": [
            "3+ years production ML (Python, PyTorch or TensorFlow)",
            "Experience shipping models with CI/CD and Docker",
            "Comfortable with SQL and feature stores",
            "Strong communication; collaborate with product and data teams",
        ],
        "skills": ["python", "pytorch", "mlops", "sql", "docker"],
        "tags": ["recommendation systems", "model deployment"],
        "url": "https://example.com/jobs/ml-engineer",
    },
    {
        "id": "offline-data-analyst",
        "title": "Data Analyst",
        "company": "Northwind Analytics",
        "location": "New York, NY",
        "workplace_type": "Hybrid",
        "job_type": "Full-time",
        "salary": "$95k - $115k",
        "description": (
            "Analyze product growth funnels, build dashboards, and partner "
            "with marketing to improve acquisition efficiency."
        ),
        "requirements": [
            "Advanced SQL and a BI tool (Tableau, Power BI, or Looker)",
            "Comfort with experimentation and statistical significance",
            "Clear communication of insights to non-technical stakeholders",
        ],
        "skills": ["sql", "tableau", "statistics"],
        "tags": ["growth analytics", "dashboards", "experimentation"],
        "url": "https://example.com/jobs/data-analyst",
    },
    {
        "id": "offline-frontend",
        "title": "Frontend Engineer (React)",
        "company": "PixelCraft",
        "location": "Austin, TX",
        "workplace_type": "Onsite",
        "job_type": "Contract",
        "salary": "$70 - $90/hr",
        "description": (
            "Implement new design system components, improve accessibility, "
            "and optimize bundle size for a marketing site."
        ),
        "requirements": [
            "Expertise with React and modern TypeScript tooling",
            "Accessibility (ARIA) and performance best practices",
            "Experience with component libraries and Storybook",
        ],
        "skills": ["react", "typescript", "accessibility"],
        "tags": ["design systems", "performance"],
        "url": "https://example.com/jobs/frontend-engineer",
    },
]


# -----------------------------
# Pydantic schemas
# -----------------------------
class NERPayload(BaseModel):
    titles: List[str] = Field(default_factory=list)
    skills: List[str] = Field(default_factory=list)
    locations: List[str] = Field(default_factory=list)


class JobPosting(BaseModel):
    id: str
    title: str
    company: str
    location: str
    workplace_type: Optional[str] = None
    job_type: Optional[str] = None
    salary: Optional[str] = None
    description: str
    requirements: List[str] = Field(default_factory=list)
    skills: List[str] = Field(default_factory=list)
    tags: List[str] = Field(default_factory=list)
    url: Optional[str] = None
    posted_at: Optional[str] = None
    source: str = "external"
    ner: NERPayload
    benefits: List[str] = Field(default_factory=list)
    industry: Optional[str] = None
    function: Optional[str] = None
    required_experience: Optional[str] = None
    required_education: Optional[str] = None


class JobFilters(BaseModel):
    query: Optional[str] = None
    location: Optional[str] = None
    job_type: Optional[List[str]] = None
    workplace_type: Optional[List[str]] = None
    skills: Optional[List[str]] = None
    limit: int = Field(default=25, ge=1, le=100)
    offset: int = Field(default=0, ge=0)

    model_config = ConfigDict(str_strip_whitespace=True)


class JobSearchResponse(BaseModel):
    total: int
    jobs: List[JobPosting]


class CityStat(BaseModel):
    city: str
    count: int


class CityStatsResponse(BaseModel):
    generated_at: datetime
    total_cities: int
    stats: List[CityStat]


class ApplicantProfile(BaseModel):
    name: str = ""
    email: Optional[str]
    phone: Optional[str]
    linkedin: Optional[str]
    portfolio: Optional[str]
    summary: Optional[str]
    location: Optional[str]
    years_experience: Optional[float]
    skills: List[str] = Field(default_factory=list)
    achievements: List[str] = Field(default_factory=list)
    experience: List[str] = Field(default_factory=list, description="Plain text bullets or sentences.")
    education: List[str] = Field(default_factory=list)
    resume_text: Optional[str]


class JobContext(BaseModel):
    job_id: Optional[str]
    title: str
    company: str
    location: Optional[str]
    description: str
    requirements: List[str] = Field(default_factory=list)
    tags: List[str] = Field(default_factory=list)
    salary: Optional[str]
    workplace_type: Optional[str]
    job_type: Optional[str]


class CoverLetterRequest(BaseModel):
    profile: ApplicantProfile
    job: JobContext
    tone: str = Field(default="Professional")
    length: str = Field(default="Medium")


class ResumeRequest(BaseModel):
    profile: ApplicantProfile
    job: JobContext
    focus_areas: Optional[List[str]] = None
    include_projects: bool = True


class DocumentResponse(BaseModel):
    text: str
    model: str
    generated_at: datetime
    warnings: Optional[List[str]] = None


class NERRequest(BaseModel):
    text: str


# -----------------------------
# NER pipeline
# -----------------------------


@dataclass
class JobSearchMeta:
    text: str
    location: str
    job_type: Optional[str]
    workplace_type: Optional[str]
    skills: Set[str]

class JobNER:
    """spaCy-based NER helper with additional skill/title heuristics."""

    def __init__(self, model_name: str = SPACY_MODEL, skills_lexicon: Optional[Iterable[str]] = None):
        LOGGER.info("Loading spaCy model: %s", model_name)
        try:
            self.nlp = spacy.load(model_name)
            self._supports_noun_chunks = True
            self._has_ner = True
        except OSError:
            LOGGER.warning(
                "spaCy model '%s' not found. Falling back to blank 'en' model; "
                "titles/locations extraction will be heuristic-only. Install it via "
                "'python -m spacy download %s' for best results.",
                model_name,
                model_name,
            )
            self.nlp = spacy.blank("en")
            if "sentencizer" not in self.nlp.pipe_names:
                self.nlp.add_pipe("sentencizer")
            self._supports_noun_chunks = False
            self._has_ner = False
        else:
            self._supports_noun_chunks = self.nlp.has_pipe("parser")
            self._has_ner = self.nlp.has_pipe("ner")

        self.matcher = PhraseMatcher(self.nlp.vocab, attr="LOWER")
        phrases = {skill.strip().lower() for skill in (skills_lexicon or DEFAULT_SKILLS) if skill.strip()}
        self.matcher.add("SKILL", [self.nlp.make_doc(skill) for skill in sorted(phrases)])

    def extract(self, text: str) -> NERPayload:
        doc = self.nlp(text)

        if self._supports_noun_chunks:
            titles = [
                chunk.text.strip()
                for chunk in doc.noun_chunks
                if any(term in chunk.text.lower() for term in TITLE_TERMS)
            ]
        else:
            titles = self._fallback_titles(text)

        if self._has_ner:
            locations = sorted({ent.text.strip() for ent in doc.ents if ent.label_ in {"GPE", "LOC", "FAC"}})
        else:
            locations = self._fallback_locations(text)

        skills = set()
        matches = self.matcher(doc)
        for _, start, end in matches:
            skills.add(doc[start:end].text.strip())

        return NERPayload(
            titles=sorted(set(titles)),
            skills=sorted(skills),
            locations=locations,
        )

    @staticmethod
    def _fallback_titles(text: str) -> List[str]:
        titles: List[str] = []
        for fragment in re.split("[\n.;]", text):
            cleaned = fragment.strip()
            if not cleaned:
                continue
            lowered = cleaned.lower()
            if any(term in lowered for term in TITLE_TERMS):
                titles.append(cleaned[:80])
        return titles

    @staticmethod
    def _fallback_locations(text: str) -> List[str]:
        candidates: List[str] = []
        remote_keywords = {"remote", "hybrid"}
        lowered = text.lower()
        for keyword in remote_keywords:
            if keyword in lowered:
                candidates.append(keyword.title())
        pattern = re.compile(r"\b(?:in|at)\s+([A-Z][A-Za-z]+(?:[\s,-][A-Z][A-Za-z]+){0,2})")
        for match in pattern.finditer(text):
            location = match.group(1).strip()
            if location and location not in candidates:
                candidates.append(location)
        return candidates


# -----------------------------
# Data ingestion / repository
# -----------------------------
class JobRepository:
    """In-memory aggregator that merges scraped, dataset, and API job sources."""
    def __init__(
        self,
        max_jobs: int,
        scraped_dir: Path,
        extractor: JobNER,
    ) -> None:
        self.max_jobs = max_jobs
        self.scraped_dir = scraped_dir
        self.extractor = extractor
        self.jobs: List[JobPosting] = []
        self._jobs_by_id: Dict[str, JobPosting] = {}
        self._search_meta: Dict[str, JobSearchMeta] = {}
        self.dataset_jobs: List[JobPosting] = self._load_local_dataset()
        self.refresh()

    def refresh(self) -> None:
        LOGGER.info("Refreshing job cache...")
        scraped_jobs = self._load_scraped_jobs()
        external_jobs = self._load_external_api_jobs()

        merged: Dict[str, JobPosting] = {}
        dataset_jobs = self.dataset_jobs or []
        for job in scraped_jobs + external_jobs + dataset_jobs:
            if job and job.id not in merged:
                merged[job.id] = job

        self.jobs = list(merged.values())[: self.max_jobs]
        self._jobs_by_id = {job.id: job for job in self.jobs}
        self._search_meta = self._build_search_meta()
        LOGGER.info(
            "Loaded %s jobs (dataset=%s local=%s external=%s)",
            len(self.jobs),
            len(dataset_jobs),
            len(scraped_jobs),
            len(external_jobs),
        )

    def get(self, job_id: str) -> Optional[JobPosting]:
        return self._jobs_by_id.get(job_id)

    def search(self, filters: JobFilters) -> Tuple[List[JobPosting], int]:
        query = filters.query.lower().strip() if filters.query else None
        location = filters.location.lower().strip() if filters.location else None
        job_types = {jt.lower() for jt in filters.job_type} if filters.job_type else None
        workplace_types = {wp.lower() for wp in filters.workplace_type} if filters.workplace_type else None
        required_skills = {skill.lower() for skill in filters.skills} if filters.skills else None

        matched: List[JobPosting] = []
        for job in self.jobs:
            meta = self._search_meta.get(job.id)
            if not meta:
                continue
            if query and query not in meta.text:
                continue
            if location and location not in meta.location:
                continue
            if job_types and (meta.job_type is None or meta.job_type not in job_types):
                continue
            if workplace_types and (
                meta.workplace_type is None or meta.workplace_type not in workplace_types
            ):
                continue
            if required_skills and not (required_skills & meta.skills):
                continue
            matched.append(job)

        total = len(matched)
        start = filters.offset
        end = start + filters.limit
        return matched[start:end], total

    def jobs_per_city(self, top_n: int = 15) -> List[CityStat]:
        counts = Counter()
        for job in self.jobs:
            city = self._extract_city(job.location)
            if city:
                counts[city] += 1

        most_common = counts.most_common(top_n)
        return [CityStat(city=city, count=count) for city, count in most_common]

    def _build_search_meta(self) -> Dict[str, JobSearchMeta]:
        meta: Dict[str, JobSearchMeta] = {}
        for job in self.jobs:
            parts = [job.title, job.company, job.description]
            if job.tags:
                parts.append(" ".join(job.tags))
            combined = " ".join(part.strip() for part in parts if part)
            if len(combined) > SEARCH_TEXT_MAX_CHARS:
                combined = combined[:SEARCH_TEXT_MAX_CHARS]
            meta[job.id] = JobSearchMeta(
                text=combined.lower(),
                location=(job.location or "").lower(),
                job_type=job.job_type.lower() if job.job_type else None,
                workplace_type=job.workplace_type.lower() if job.workplace_type else None,
                skills={skill.lower() for skill in job.skills},
            )
        return meta

    def _extract_city(self, location: Optional[str]) -> Optional[str]:
        if not location:
            return None
        text = str(location).strip()
        lowered = text.lower()
        if any(keyword in lowered for keyword in ("remote", "hybrid")):
            return None
        text = re.split(r"\s-\s", text)[0]
        text = re.split(r"[()/]", text)[0]
        city = text.split(",")[0].strip()
        return city or None

    def _load_scraped_jobs(self) -> List[JobPosting]:
        jobs: List[JobPosting] = []
        if not self.scraped_dir.exists():
            return jobs

        for file in self.scraped_dir.glob("*.json*"):
            try:
                text = file.read_text(encoding="utf-8")
                if file.suffix == ".jsonl":
                    records = [json.loads(line) for line in text.splitlines() if line.strip()]
                else:
                    records = json.loads(text)
                    if isinstance(records, dict):
                        records = records.get("jobs", [])
                for record in records:
                    job = self._safe_normalize_record(record, source="scraped")
                    if job:
                        jobs.append(job)
            except Exception as exc:
                LOGGER.warning("Could not parse %s: %s", file, exc)
        return jobs

    def _load_local_dataset(self) -> List[JobPosting]:
        jobs: List[JobPosting] = []
        if DATASET_PATH.exists():
            try:
                with DATASET_PATH.open("r", encoding="utf-8") as f:
                    reader = csv.DictReader(f)
                    for row in reader:
                        company_profile = row.get("company_profile") or ""
                        company = (
                            row.get("department")
                            or row.get("function")
                            or row.get("companyName")
                            or row.get("company")
                            or row.get("company_id")
                            or (company_profile.split(".")[0][:80] if company_profile else "Company Confidential")
                        )
                        description_text = (
                            row.get("description")
                            or self._strip_html(row.get("job_posting_html"))
                            or row.get("job_posting")
                            or company_profile
                        )
                        requirements_text = row.get("requirements") or row.get("job_posting") or ""
                        benefits_text = row.get("benefits") or ""
                        location = row.get("location") or row.get("city")
                        if not location:
                            location_parts = [row.get("city"), row.get("state"), row.get("country")]
                            location = ", ".join(part for part in location_parts if part)
                        telecommute_flag = str(row.get("telecommuting") or "").strip().lower()
                        record = {
                            "id": row.get("job_id") or row.get("document_id"),
                            "title": row.get("title") or row.get("position_name") or row.get("job_title"),
                            "company": company,
                            "location": location,
                            "city": row.get("city"),
                            "state": row.get("state"),
                            "country": row.get("country"),
                            "salary": row.get("salary_range"),
                            "description": description_text,
                            "requirements": self._split_text_block(requirements_text),
                            "job_requirements": requirements_text,
                            "benefits": self._split_text_block(benefits_text),
                            "employment_type": row.get("employment_type") or row.get("category"),
                            "job_type": row.get("employment_type") or row.get("category"),
                            "workplace_type": "Remote" if telecommute_flag in {"1", "true", "yes"} else None,
                            "url": row.get("job_url") or row.get("dataset_url"),
                            "industry": row.get("industry") or row.get("dataset_title"),
                            "function": row.get("function") or row.get("dataset_source"),
                            "required_experience": row.get("required_experience"),
                            "required_education": row.get("required_education"),
                            "source": row.get("source"),
                            "category": row.get("category"),
                        }
                        job = self._safe_normalize_record(record, source="local_dataset")
                        if job:
                            jobs.append(job)
                        if len(jobs) >= self.max_jobs:
                            break
            except Exception as exc:
                LOGGER.error("Failed to load local dataset %s: %s", DATASET_PATH, exc)
        else:
            LOGGER.info("Local dataset not found at %s", DATASET_PATH)

        if not jobs:
            LOGGER.warning(
                "No dataset jobs available; using built-in offline samples so the UI remains usable."
            )
            jobs = self._offline_sample_jobs()

        return jobs

    def _offline_sample_jobs(self) -> List[JobPosting]:
        """Convert offline sample dicts into normalized JobPosting objects."""
        jobs: List[JobPosting] = []
        for record in OFFLINE_SAMPLE_JOBS:
            job = self._safe_normalize_record(record, source="offline_sample")
            if job:
                jobs.append(job)
        return jobs


    def _load_external_api_jobs(self) -> List[JobPosting]:
        jobs: List[JobPosting] = []
        with ThreadPoolExecutor(max_workers=2) as executor:
            futures = {
                executor.submit(self._fetch_arbeitnow_jobs, limit=ARBEITNOW_LIMIT): "arbeitnow",
                executor.submit(self._fetch_themuse_jobs, max_pages=THE_MUSE_PAGES): "themuse",
            }
            for future, label in futures.items():
                try:
                    jobs.extend(future.result())
                except Exception as exc:
                    LOGGER.warning("External job fetch failed (%s): %s", label, exc)
        return jobs

    def _fetch_arbeitnow_jobs(self, limit: int) -> List[JobPosting]:
        url = "https://www.arbeitnow.com/api/job-board-api"
        try:
            response = httpx.get(url, timeout=JOB_API_TIMEOUT)
            response.raise_for_status()
        except httpx.HTTPError as exc:
            LOGGER.warning("Arbeitnow API failed: %s", exc)
            return []

        payload = response.json() or {}
        records = payload.get("data", [])
        jobs: List[JobPosting] = []
        for record in records[:limit]:
            highlights = record.get("job_highlights") or {}
            highlight_requirements: List[str] = []
            if isinstance(highlights, dict):
                for section in ["Qualifications", "Responsibilities", "Requirements"]:
                    values = highlights.get(section) or []
                    if isinstance(values, list):
                        highlight_requirements.extend([self._strip_html(val) for val in values if val])
            normalized = {
                "id": f"arbeitnow-{record.get('slug') or record.get('id') or record.get('title')}",
                "title": record.get("title"),
                "company": record.get("company_name"),
                "location": record.get("location"),
                "workplace_type": "Remote" if record.get("remote") else None,
                "job_type": (record.get("job_types") or [None])[0],
                "employment_type": record.get("employment_type"),
                "description": self._strip_html(record.get("description") or record.get("slug")),
                "requirements": highlight_requirements or record.get("tags") or [],
                "job_requirements": "\n".join(highlight_requirements),
                "skills": record.get("tags") or [],
                "salary": record.get("salary"),
                "url": record.get("url"),
                "job_apply_url": record.get("apply_url"),
                "posted_at": record.get("created_at"),
                "job_highlights": highlights,
            }
            job = self._safe_normalize_record(normalized, source="arbeitnow")
            if job:
                jobs.append(job)
        return jobs

    def _fetch_themuse_jobs(self, max_pages: int) -> List[JobPosting]:
        base_url = "https://www.themuse.com/api/public/jobs"
        jobs: List[JobPosting] = []
        for page in range(1, max_pages + 1):
            try:
                response = httpx.get(base_url, params={"page": page}, timeout=JOB_API_TIMEOUT)
                response.raise_for_status()
            except httpx.HTTPError as exc:
                LOGGER.warning("The Muse API failed (page %s): %s", page, exc)
                break

            data = response.json() or {}
            results = data.get("results", [])
            if not results:
                break
            for record in results:
                locations = [loc.get("name") for loc in record.get("locations", []) if loc.get("name")]
                categories = [cat.get("name") for cat in record.get("categories", []) if cat.get("name")]
                levels = [lvl.get("name") for lvl in record.get("levels", []) if lvl.get("name")]
                contents = record.get("contents") or ""
                plain_text = self._strip_html(contents)
                extracted_requirements = self._split_text_block(plain_text)[:10]
                normalized = {
                    "id": f"themuse-{record.get('id')}",
                    "title": record.get("name"),
                    "company": (record.get("company") or {}).get("name"),
                    "location": ", ".join(locations),
                    "job_type": record.get("type"),
                    "description": plain_text,
                    "requirements": extracted_requirements or levels,
                    "job_requirements": "\n".join(extracted_requirements),
                    "skills": categories,
                    "url": (record.get("refs") or {}).get("landing_page"),
                    "job_apply_url": (record.get("refs") or {}).get("landing_page"),
                    "posted_at": record.get("publication_date"),
                    "salary": None,
                }
                job = self._safe_normalize_record(normalized, source="themuse")
                if job:
                    jobs.append(job)
        return jobs

    def _safe_normalize_record(self, record: Dict[str, Any], source: str) -> Optional[JobPosting]:
        """Normalize a job record while tolerating malformed inputs."""
        try:
            return self._normalize_record(record, source=source)
        except Exception as exc:
            LOGGER.warning("Normalization failed for %s record: %s", source, exc)
            return None

    def _normalize_record(self, record: Dict[str, Any], source: str) -> Optional[JobPosting]:
        title = record.get("title") or record.get("job_title") or record.get("jobTitle")
        company = record.get("company") or record.get("company_name") or record.get("companyName") or record.get("employer")
        description = (
            record.get("description")
            or record.get("job_description")
            or record.get("jobDescription")
            or record.get("body")
            or ""
        )

        if not title or not description:
            return None

        requirements = self._extract_requirements(record)
        skills = self._extract_skills(record)
        tags = sorted(set(skills + requirements))
        benefits = self._extract_benefits(record)
        job_requirements_field = record.get("job_requirements")
        if isinstance(job_requirements_field, list):
            job_requirements_text = " ".join(str(item) for item in job_requirements_field if item)
        elif isinstance(job_requirements_field, str):
            job_requirements_text = job_requirements_field
        else:
            job_requirements_text = ""
        text_block = " ".join(
            part for part in (title, company or "", description, job_requirements_text) if part
        )
        ner = self.extractor.extract(text_block)

        location = (
            record.get("location")
            or record.get("job_location")
            or record.get("jobLocation")
            or self._compose_location(record)
            or "Unknown"
        )
        fallback_key = f"{title}|{company or ''}|{location or ''}|{source}"
        stable_hash = hashlib.sha1(fallback_key.encode("utf-8", errors="ignore")).hexdigest()[:12]
        job_id = str(
            record.get("id")
            or record.get("job_id")
            or record.get("jobId")
            or record.get("posting_id")
            or f"{source}-{stable_hash}"
        )
        workplace_type = (
            record.get("workplace_type")
            or record.get("workplaceType")
            or record.get("onsite_remote")
            or record.get("remote_type")
        )
        job_type = (
            record.get("employment_type")
            or record.get("job_type")
            or record.get("employmentType")
            or record.get("job_schedule_type")
        )
        salary = (
            record.get("salary")
            or record.get("compensation")
            or record.get("pay")
            or self._compose_salary(record)
        )
        posted_at = self._parse_date(
            record.get("date")
            or record.get("listedAt")
            or record.get("postedAt")
            or record.get("job_posted_date")
            or record.get("publication_date")
        )
        url = (
            record.get("url")
            or record.get("job_url")
            or record.get("jobUrl")
            or record.get("job_apply_url")
            or record.get("apply_url")
        )

        return JobPosting(
            id=job_id,
            title=title,
            company=company or "Unknown",
            location=location,
            workplace_type=workplace_type,
            job_type=job_type,
            salary=salary,
            description=description,
            requirements=requirements,
            skills=skills,
            tags=tags,
            url=url,
            posted_at=posted_at,
            source=source,
            ner=ner,
            benefits=benefits,
        )

    def _compose_location(self, record: Dict[str, Any]) -> Optional[str]:
        city = record.get("city") or record.get("job_city")
        state = record.get("state") or record.get("job_state")
        country = record.get("country") or record.get("job_country")
        parts = [
            str(part).strip()
            for part in (city, state, country)
            if isinstance(part, (str, int, float)) and str(part).strip()
        ]
        return ", ".join(parts) if parts else None

    def _compose_salary(self, record: Dict[str, Any]) -> Optional[str]:
        if record.get("salary"):
            return record["salary"]
        pay_min = record.get("pay_min") or record.get("salary_min")
        pay_max = record.get("pay_max") or record.get("salary_max")
        currency = record.get("currency") or record.get("salary_currency")
        period = record.get("salary_period")
        if pay_min or pay_max:
            range_str = f"{pay_min or '?'} - {pay_max or '?'}"
            if currency:
                range_str = f"{currency} {range_str}"
            if period:
                range_str = f"{range_str} / {period}"
            return range_str
        return None

    def _extract_requirements(self, record: Dict[str, Any]) -> List[str]:
        from_record = []
        if "requirements" in record and isinstance(record["requirements"], list):
            from_record = [str(r) for r in record["requirements"] if r]
        elif "job_highlights" in record:
            highlights = record["job_highlights"]
            if isinstance(highlights, dict):
                quals = highlights.get("Qualifications") or highlights.get("qualifications")
                if isinstance(quals, list):
                    from_record = [str(q) for q in quals if q]
        elif "jobQualifications" in record:
            quals = record["jobQualifications"]
            if isinstance(quals, list):
                from_record = [str(q) for q in quals if q]
        elif isinstance(record.get("job_requirements"), list):
            from_record = [str(item) for item in record["job_requirements"] if item]
        elif isinstance(record.get("job_requirements"), str):
            from_record = self._split_text_block(record["job_requirements"])
        elif isinstance(record.get("qualifications"), str):
            from_record = self._split_text_block(record["qualifications"])
        elif isinstance(record.get("responsibilities"), str):
            from_record = self._split_text_block(record["responsibilities"])
        return from_record

    def _extract_skills(self, record: Dict[str, Any]) -> List[str]:
        skills_field = (
            record.get("skills")
            or record.get("jobSkills")
            or record.get("top_skills")
            or record.get("skills_required")
        )
        if isinstance(skills_field, list):
            return [str(skill) for skill in skills_field if skill]
        if isinstance(skills_field, str):
            return [skill.strip() for skill in skills_field.split(",") if skill.strip()]
        return []

    def _extract_benefits(self, record: Dict[str, Any]) -> List[str]:
        benefits_field = record.get("benefits")
        if isinstance(benefits_field, list):
            return [str(benefit) for benefit in benefits_field if benefit]
        if isinstance(benefits_field, str):
            return self._split_text_block(benefits_field)
        return []

    def _split_text_block(self, text: Optional[str]) -> List[str]:
        if not text:
            return []
        parts = re.split(r"[\n\r•;-]+", str(text))
        return [part.strip(" .") for part in parts if part and part.strip(" .")]

    def _parse_date(self, raw: Any) -> Optional[str]:
        if not raw:
            return None
        if isinstance(raw, (int, float)):
            # treat as unix timestamp (ms vs s)
            try:
                if raw > 10**12:
                    raw = raw / 1000.0
                return datetime.utcfromtimestamp(raw).isoformat()
            except Exception:
                return None
        if isinstance(raw, str):
            try:
                return datetime.fromisoformat(raw.replace("Z", "+00:00")).isoformat()
            except Exception:
                return raw
        return None

    @staticmethod
    def _strip_html(text: Optional[str]) -> str:
        if not text:
            return ""
        cleaned = re.sub(r"<[^>]+>", " ", unescape(text))
        return " ".join(cleaned.split())


# -----------------------------
# Ollama client
# -----------------------------
class OllamaClient:
    """Minimal HTTP client for issuing synchronous prompts to Ollama."""
    def __init__(self, base_url: str = OLLAMA_URL, model: str = OLLAMA_MODEL) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self._client = httpx.Client(timeout=180.0)

    def generate(self, prompt: str, system: Optional[str] = None, temperature: float = 0.2) -> str:
        payload: Dict[str, Any] = {
            "model": self.model,
            "prompt": prompt if system is None else f"<<SYS>>\n{system}\n<</SYS>>\n\n{prompt}",
            "stream": False,
            "options": {"temperature": temperature, "num_ctx": OLLAMA_CONTEXT},
        }
        try:
            response = self._client.post(f"{self.base_url}/api/generate", json=payload)
            response.raise_for_status()
        except httpx.RequestError as exc:  # pragma: no cover - network failure
            raise HTTPException(status_code=502, detail=f"Ollama unreachable: {exc}") from exc
        except httpx.HTTPStatusError as exc:  # pragma: no cover - API failure
            raise HTTPException(status_code=502, detail=f"Ollama error: {exc.response.text}") from exc

        data = response.json()
        text = data.get("response")
        if not text:
            raise HTTPException(status_code=502, detail="Ollama returned an empty response.")
        return text.strip()



def _read_pdf_text(path: Path) -> str:
    """Read text from a PDF file, returning a single whitespace-normalized string."""
    if not path.exists():
        LOGGER.warning("Harvard PDF guide not found at %s", path)
        return ""
    try:
        from pypdf import PdfReader  # type: ignore[import]
    except ImportError:
        LOGGER.warning("pypdf is not installed; Harvard PDF guide will be ignored.")
        return ""
    try:
        reader = PdfReader(str(path))
        chunks: List[str] = []
        for page in reader.pages:
            txt = page.extract_text() or ""
            if txt:
                chunks.append(txt)
        text = "\n".join(chunks)
        # Collapse whitespace so it fits cleanly into the system prompt
        return " ".join(text.split())
    except Exception as exc:  # pragma: no cover - defensive
        LOGGER.warning("Failed to read Harvard PDF guide at %s: %s", path, exc)
        return ""


def _read_docx_text(path: Path) -> str:
    """Read text from a DOCX file, returning a single whitespace-normalized string."""
    if not path.exists():
        LOGGER.warning("Harvard DOCX template not found at %s", path)
        return ""
    try:
        from docx import Document  # type: ignore[import]
    except ImportError:
        LOGGER.warning("python-docx is not installed; Harvard DOCX template will be ignored.")
        return ""
    try:
        doc = Document(str(path))
        paragraphs = [p.text for p in doc.paragraphs if p.text]
        text = "\n".join(paragraphs)
        return " ".join(text.split())
    except Exception as exc:  # pragma: no cover - defensive
        LOGGER.warning("Failed to read Harvard DOCX template at %s: %s", path, exc)
        return ""


def _read_xml_text(path: Path) -> str:
    """Read text from an XML-exported DOCX to preserve layout cues."""
    if not path.exists():
        LOGGER.warning("Harvard XML template not found at %s", path)
        return ""
    try:
        import xml.etree.ElementTree as ET

        tree = ET.parse(str(path))
        root = tree.getroot()
        texts: List[str] = []
        for elem in root.iter():
            if elem.text and elem.text.strip():
                texts.append(elem.text.strip())
        text = " ".join(texts)
        return " ".join(text.split())
    except Exception as exc:  # pragma: no cover - defensive
        LOGGER.warning("Failed to read Harvard XML template at %s: %s", path, exc)
        return ""


def _split_resume_cover_sections(guide_text: str) -> Tuple[str, str]:
    """Best-effort split of the Harvard guide into resume vs cover-letter portions."""
    if not guide_text:
        return "", ""
    lowered = guide_text.lower()
    marker = "write an effective cover letter"
    idx = lowered.find(marker)
    if idx == -1:
        # Could not find the explicit marker; return the full text as resume guide.
        return guide_text, ""
    resume_part = guide_text[:idx]
    cover_part = guide_text[idx:]
    return resume_part, cover_part



class DocumentGenerator:
    """High-level wrapper that builds prompts and calls Ollama for documents."""

    def __init__(self, client: "OllamaClient") -> None:
        self.client = client

        # Load Harvard style material once at startup so each generation
        # can condition on the real guide + template instead of hard-coded text.
        guide_text = _read_pdf_text(HARVARD_RESUME_PDF)
        resume_guide, cover_guide = _split_resume_cover_sections(guide_text)
        template_text = _read_docx_text(HARVARD_RESUME_DOCX)
        template_xml = _read_xml_text(HARVARD_RESUME_XML)

        def _trim(text: str) -> str:
            if not text:
                return ""
            if len(text) <= HARVARD_STYLE_MAX_CHARS:
                return text
            return text[:HARVARD_STYLE_MAX_CHARS].rsplit(" ", 1)[0] + "..."

        self.resume_guide = _trim(resume_guide)
        self.cover_letter_guide = _trim(cover_guide)
        self.resume_template = _trim(template_text)
        self.resume_template_xml = _trim(template_xml)

        if self.resume_guide or self.cover_letter_guide or self.resume_template or self.resume_template_xml:
            LOGGER.info(
                "Loaded Harvard style resources "
                "(resume_guide=%s chars, cover_letter_guide=%s chars, resume_template=%s chars, resume_template_xml=%s chars)",
                len(self.resume_guide),
                len(self.cover_letter_guide),
                len(self.resume_template),
                len(self.resume_template_xml),
            )
        else:
            LOGGER.warning(
                "No Harvard style resources could be loaded; "
                "falling back to prompt-only formatting."
            )

    @staticmethod
    def _truncate_text(value: Optional[str], limit: int) -> str:
        if not value:
            return ""
        text = value.strip()
        if len(text) <= limit:
            return text
        truncated = text[:limit].rsplit(" ", 1)[0]
        return f"{truncated}..."

    @staticmethod
    def _trim_list(values: Iterable[str], limit: int, item_chars: int) -> List[str]:
        trimmed: List[str] = []
        for value in values:
            cleaned = (value or "").strip()
            if not cleaned:
                continue
            if len(cleaned) > item_chars:
                cleaned = cleaned[:item_chars].rsplit(" ", 1)[0].rstrip(",.;")
                cleaned = f"{cleaned}..."
            trimmed.append(cleaned)
            if len(trimmed) >= limit:
                break
        return trimmed

    def _resume_style_hint(self) -> str:
        """Short hint appended to the system prompt for resumes."""
        if not (self.resume_guide or self.resume_template):
            return ""
        parts: List[str] = []
        if self.resume_guide:
            parts.append(
                "Harvard College resume guide (for structure, section ordering, and tone):\n"
                f"{self.resume_guide}"
            )
        if self.resume_template:
            parts.append(
                "Harvard 2025 resume template (for exact headings and layout cues):\n"
                f"{self.resume_template}"
            )
        if self.resume_template_xml:
            parts.append(
                "Layout extracted from Harvard 2025 XML (preserve spacing, bullet usage, and section order):\n"
                f"{self.resume_template_xml}"
            )
        joined = "\n\n".join(parts)
        return (
            "Base the resume format and tone strictly on the following Harvard materials. "
            "Do not mention these sources explicitly in the output; just follow their style.\n\n"
            f"{joined}\n\n"
        )

    def _cover_letter_style_hint(self) -> str:
        """Short hint appended to the system prompt for cover letters."""
        if not self.cover_letter_guide:
            # Fall back to resume guide if we at least have that; structure is still useful.
            if not self.resume_guide:
                return ""
            guide = self.resume_guide
        else:
            guide = self.cover_letter_guide
        return (
            "Follow the formatting, tone, and content guidance from the Harvard cover-letter section below. "
            "Do not reference this guide explicitly in the letter.\n\n"
            f"{guide}\n\n"
        )

    def _cover_letter_length_rules(self, length_hint: str) -> str:
        """Return concise guidance for the requested cover-letter length."""
        hint = (length_hint or "").strip().lower()
        if hint == "short":
            return "Target 120-150 words; 2-sentence intro, 2 bullets, 2-sentence close."
        if hint == "long":
            return "Target 260-320 words; 3-sentence intro, 3 bullets, 3-sentence close."
        return "Target 180-230 words; 3-sentence intro, 3 bullets, 2-sentence close."

    def generate_cover_letter(self, request: "CoverLetterRequest") -> str:
        profile = request.profile
        job = request.job
        tone = request.tone.title()
        length_hint = request.length.title()

        job_requirements = self._trim_list(
            job.requirements, PROMPT_JOB_REQUIREMENTS, PROMPT_ITEM_CHARS
        )
        job_description = self._truncate_text(job.description, PROMPT_DESCRIPTION_CHARS)
        requirement_block = "\n".join(job_requirements) if job_requirements else job_description or "N/A"
        achievements = self._trim_list(
            profile.achievements, PROMPT_PROFILE_ITEMS, PROMPT_ITEM_CHARS
        )
        achievements_block = "\n".join(achievements) or "N/A"
        skills_line = ", ".join(profile.skills[:PROMPT_PROFILE_ITEMS]) or "N/A"

        length_rule = self._cover_letter_length_rules(length_hint)

        system = (
            "You are a Harvard Mignone Center for Career Success advisor. "
            "Write concise, tailored cover letters using this exact structure: "
            "1) CONTACT line: Name | Email | Phone | LinkedIn (no labels). "
            "2) Date. "
            "3) Employer block: Company, City (or 'Remote'), 'Hiring Manager'. "
            "4) Subject: Re: <role> at <company>. "
            "5) Intro paragraph: 2–3 sentences on why the candidate fits. "
            "6) Evidence paragraph: 3 bullets; each begins with an action verb and includes a quantified result. "
            "7) Close paragraph: 2 sentences with enthusiasm and a call-to-action. "
            "End with 'Sincerely,' and the name. "
            "Avoid clichés, and do not repeat the job title more than once. "
        )

        style_hint = self._cover_letter_style_hint()
        if style_hint:
            system += style_hint

        prompt = f"""
Role: {job.title} at {job.company}
Location: {job.location or "Remote"}
Tone: {tone} | Length: {length_hint}
Length rule: {length_rule}

Applicant:
- Name: {profile.name or "Unknown"}
- Contact: {profile.email or "N/A"} | {profile.phone or "N/A"} | {profile.linkedin or "N/A"}
- Summary: {self._truncate_text(profile.summary, PROMPT_SUMMARY_CHARS) or "N/A"}
- Skills: {skills_line or "N/A"}
- Key achievements (use at least two, quantify impact): {achievements_block}

Job requirements / highlights (align evidence to these):
{requirement_block}

Write the cover letter now following the structure above.
"""
        raw = self.client.generate(prompt.strip(), system=system, temperature=0.2)
        return self._sanitize_output(raw)

    def generate_harvard_resume(self, request: "ResumeRequest") -> str:
        profile = request.profile
        job = request.job
        focus_items = request.focus_areas or job.tags or profile.skills
        focus_line = ", ".join(focus_items[:PROMPT_PROFILE_ITEMS]) if focus_items else "N/A"
        summary = self._truncate_text(profile.summary, PROMPT_SUMMARY_CHARS) or (
            f"Results-driven {job.title or 'professional'} skilled in {focus_line or 'impactful delivery'} "
            "with a track record of measurable outcomes."
        )
        skills_line = ", ".join(profile.skills[:PROMPT_PROFILE_ITEMS]) or (
            focus_line or "Strategic planning, communication, stakeholder management"
        )
        experience_bullets = self._trim_list(
            profile.experience, PROMPT_PROFILE_ITEMS, PROMPT_ITEM_CHARS
        ) or [
            f"Drove {job.title or 'key initiatives'} end-to-end, coordinating cross-functional teams to exceed targets by 15%+.",
            "Implemented process improvements and automation that reduced cycle times and improved quality.",
            "Presented insights to leadership, influencing roadmap priorities and resource allocation."
        ]
        education_entries = self._trim_list(
            profile.education, PROMPT_PROFILE_ITEMS, PROMPT_ITEM_CHARS
        ) or [
            "Bachelor of Science in a relevant field — strong academic standing, rigorous quantitative curriculum."
        ]
        achievement_entries = self._trim_list(
            profile.achievements, PROMPT_PROFILE_ITEMS, PROMPT_ITEM_CHARS
        ) or [
            "Recognized for delivering high-impact projects ahead of schedule with measurable business value.",
            "Awarded for leadership and mentorship in team-based initiatives."
        ]
        job_requirements = self._trim_list(
            job.requirements, PROMPT_JOB_REQUIREMENTS, PROMPT_ITEM_CHARS
        )
        job_context = (
            "\n".join(job_requirements)
            if job_requirements
            else self._truncate_text(job.description, PROMPT_DESCRIPTION_CHARS)
        )

        system = (
            "You are an expert resume writer from Harvard's Mignone Center for Career Success. "
            "Deliver a one-page resume in Markdown that mirrors the 2025 Harvard DOCX template exactly: "
            "1) CONTACT line (single line): Name | Email | Phone | LinkedIn | Location. "
            "2) Education. "
            "3) Experience. "
            "4) Leadership & Service (include Projects only if relevant, otherwise fold into Leadership & Service). "
            "5) Skills & Interests. "
            "Use these headings in Title Case (not ALL CAPS), bold them, and keep spacing tight (single blank line between sections). "
            "Bullet accomplishment statements must be 12–18 words with quantified impact; avoid personal pronouns. "
            "Do not include warnings, notices, disclaimers, alternative roles, or meta commentary. "
            "If information is missing, infer plausible, professional details—never write 'N/A' or leave sections blank. "
        )

        style_hint = self._resume_style_hint()
        if style_hint:
            system += style_hint

        experience_block = "\n".join(experience_bullets) or "N/A"
        education_block = "\n".join(education_entries) or "N/A"
        achievements_block = "\n".join(achievement_entries) or "N/A"

        prompt = f"""
Create a Harvard-format resume targeting the role "{job.title}" at "{job.company}".

Applicant data:
Name: {profile.name or "Candidate Name"}
Email: {profile.email or "candidate@example.com"}
Phone: {profile.phone or "555-123-4567"}
LinkedIn: {profile.linkedin or "linkedin.com/in/candidate"}
Portfolio: {profile.portfolio or "portfolio.example.com"}
Summary: {summary}
Years of experience: {profile.years_experience or "5"}
Location: {profile.location or job.location or "Remote, USA"}
Skills: {skills_line}
CONTACT line (first line of the resume): {profile.name or "Candidate Name"} | {profile.email or "candidate@example.com"} | {profile.phone or "555-123-4567"} | {profile.linkedin or "linkedin.com/in/candidate"} | {profile.location or job.location or "Remote, USA"}
Experience bullets:
{experience_block}
Education entries:
{education_block}
Achievements:
{achievements_block}

Job requirements:
{job_context or "N/A"}

Focus areas to weave throughout: {focus_line}.
Ensure the output is Markdown using Harvard-compliant headings, tight accomplishment bullets (12–18 words),
and measurable results. Never include 'N/A' or empty sections; fill any gaps with professional, plausible details.
"""
        raw = self.client.generate(prompt.strip(), system=system, temperature=0.25)
        return self._sanitize_output(raw)

    @staticmethod
    def _sanitize_output(text: str) -> str:
        if not text:
            return ""
        cleaned = text.strip()
        # Strip internal system markers if the model ever echoes them.
        cleaned = re.sub(r"<<SYS>>.*?<</SYS>>", "", cleaned, flags=re.S).strip()
        # Drop obvious meta sections the model sometimes appends.
        cleaned = re.sub(
            r"\*\*Recommendation for Applicant\*\*.*", "", cleaned, flags=re.S
        ).strip()
        cleaned = re.sub(r"Note:\s+All metrics reflect.*", "", cleaned, flags=re.S | re.IGNORECASE).strip()
        cleaned = re.sub(r"(?is)^here(?:'s| is)\b.*?(cover letter|letter|draft)[:\s-]*", "", cleaned).strip()
        cleaned = re.sub(r"(?i)^below is\b.*?(cover letter|letter|draft)[:\s-]*", "", cleaned).strip()
        cleaned = re.sub(r"(?is)^notice:.*?(?:\n\s*\n|$)", "", cleaned)
        # Strip code fences the model may add.
        cleaned = re.sub(r"```(?:markdown|text)?", "", cleaned).replace("```", "")
        # Remove formatting metadata or style object reprs.
        cleaned = re.sub(r"_ParagraphStyle\([^)]*\)", "", cleaned)
        cleaned = re.sub(r"(?im)^total word count:.*$", "", cleaned)
        cleaned = re.sub(r"(?is)Formatting Notes:[\s\S]*?(?:\n\s*\n|$)", "", cleaned)
        # Remove lines starting with "NOTICE", "WARNING", or similar meta headers.
        cleaned = re.sub(r"(?im)^(notice|warning|disclaimer|guidance):.*$", "", cleaned)
        # Remove meta/disclaimer lines the LLM sometimes appends.
        filtered_lines: List[str] = []
        for line in cleaned.splitlines():
            stripped = line.strip()
            if not stripped:
                filtered_lines.append("")
                continue
            if re.search(r"(?i)^(note|disclaimer|analysis|meta|recommendation):", stripped):
                continue
            filtered_lines.append(line)
        cleaned = "\n".join(filtered_lines)
        # Collapse excessive blank lines.
        cleaned = re.sub(r"\n{3,}", "\n\n", cleaned).strip()
        return cleaned


# -----------------------------
# Dependency helpers
# -----------------------------
@lru_cache()
def get_extractor() -> JobNER:
    return JobNER()


@lru_cache()
def get_repository() -> JobRepository:
    return JobRepository(
        max_jobs=MAX_JOBS,
        scraped_dir=SCRAPED_DIR,
        extractor=get_extractor(),
    )


@lru_cache()
def get_ollama_client() -> "OllamaClient":
    """Singleton Ollama client reused across all requests."""
    return OllamaClient(base_url=OLLAMA_URL, model=OLLAMA_MODEL)


@lru_cache()
def get_doc_generator() -> DocumentGenerator:
    """Singleton DocumentGenerator that caches Harvard PDF/DOCX parsing."""
    return DocumentGenerator(get_ollama_client())


# -----------------------------
# FastAPI application
# -----------------------------
app = FastAPI(title="Job Finder Backend", version="1.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health")
def health(repo: JobRepository = Depends(get_repository)) -> Dict[str, Any]:
    return {
        "status": "ok",
        "jobs_cached": len(repo.jobs),
        "model": OLLAMA_MODEL,
        "generated_at": datetime.now(UTC).isoformat().replace("+00:00", "Z"),
    }


@app.post("/jobs/search", response_model=JobSearchResponse)
def search_jobs(filters: JobFilters, repo: JobRepository = Depends(get_repository)) -> JobSearchResponse:
    jobs, total = repo.search(filters)
    return JobSearchResponse(total=total, jobs=jobs)


@app.get("/jobs/{job_id}", response_model=JobPosting)
def get_job(job_id: str, repo: JobRepository = Depends(get_repository)) -> JobPosting:
    job = repo.get(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found.")
    return job


@app.get("/jobs/stats/cities", response_model=CityStatsResponse)
def city_stats(
    top_n: int = Query(15, ge=1, le=50),
    repo: JobRepository = Depends(get_repository),
) -> CityStatsResponse:
    stats = repo.jobs_per_city(top_n=top_n)
    return CityStatsResponse(
        generated_at=datetime.now(UTC),
        total_cities=len(stats),
        stats=stats,
    )


@app.post("/ner/extract", response_model=NERPayload)
def extract_entities(payload: NERRequest, extractor: JobNER = Depends(get_extractor)) -> NERPayload:
    if not payload.text.strip():
        raise HTTPException(status_code=400, detail="Text cannot be empty.")
    return extractor.extract(payload.text)


@app.post("/documents/cover-letter", response_model=DocumentResponse)
def generate_cover_letter(
    request: CoverLetterRequest,
    generator: DocumentGenerator = Depends(get_doc_generator),
) -> DocumentResponse:
    text = generator.generate_cover_letter(request)
    return DocumentResponse(
        text=text,
        model=generator.client.model,
        generated_at=datetime.now(UTC),
    )


@app.post("/documents/resume", response_model=DocumentResponse)
def generate_resume(
    request: ResumeRequest,
    generator: DocumentGenerator = Depends(get_doc_generator),
) -> DocumentResponse:
    text = generator.generate_harvard_resume(request)
    return DocumentResponse(
        text=text,
        model=generator.client.model,
        generated_at=datetime.now(UTC),
    )


@app.post("/jobs/refresh")
def refresh_jobs(repo: JobRepository = Depends(get_repository)) -> Dict[str, Any]:
    repo.refresh()
    return {
        "status": "ok",
        "jobs_cached": len(repo.jobs),
        "refreshed_at": datetime.now(UTC).isoformat().replace("+00:00", "Z"),
    }


if __name__ == "__main__":  # pragma: no cover
    import uvicorn

    uvicorn.run(
        "backend:app",
        host="0.0.0.0",
        port=int(os.getenv("PORT", "8080")),
        reload=True,
    )
