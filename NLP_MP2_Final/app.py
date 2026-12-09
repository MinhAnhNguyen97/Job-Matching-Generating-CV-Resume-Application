# app.py — Streamlit UI: Job Finder + Qwen-powered documents
# ---------------------------------------------------------------
# Frontend consumes FastAPI backend for job search, summaries, resumes, and cover letters.

import hashlib
import json
import os
import re
import textwrap
from contextlib import contextmanager
from datetime import UTC, datetime, timedelta
from io import BytesIO
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional

import pandas as pd
import requests
import streamlit as st
import streamlit.components.v1 as components
from docx import Document
from docx.enum.style import WD_STYLE_TYPE
from docx.shared import Pt

st.set_page_config(
    page_title="Job Finder",
    page_icon="🧭",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ----------------------
# Minimal theming polish
# ----------------------
CUSTOM_CSS = """
<style>
/**** Card look ****/
.job-card { 
  border: 1px solid rgba(0,0,0,0.08);
  border-radius: 16px; 
  padding: 16px; 
  margin-bottom: 14px; 
  box-shadow: 0 2px 12px rgba(0,0,0,0.06);
}
.job-title { font-weight: 700; font-size: 1.05rem; }
.job-subtle { color:#606770; font-size:0.9rem; }
.badge { display:inline-block; padding: 2px 8px; border-radius:999px; border:1px solid rgba(0,0,0,0.1); margin-right:6px; margin-top:6px; font-size:0.8rem; }
.btn-row { display:flex; gap:8px; flex-wrap: wrap; margin-top: 10px; }
.small-muted { color:#6b7280; font-size:0.85rem; }
.stTabs [data-baseweb="tab-list" ] { gap: 8px }
.stTabs [data-baseweb="tab" ] { padding: 10px 14px }
.section-title { font-weight:700; font-size:1.1rem; margin: 6px 0 4px; }
hr.sep { border: none; border-top:1px solid rgba(0,0,0,0.08); margin: 16px 0; }
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

# Storage for tailored resumes
st.session_state.setdefault("resumes", [])  # list of {job_id, title, company, text, created}
st.session_state.setdefault("prompt_cache", {})
st.session_state.setdefault("_state_loaded", False)

# ----------------------
# Backend bridge
# ----------------------
BACKEND_URL = os.getenv("JOB_BACKEND_URL", "http://localhost:8080")
BACKEND_TIMEOUT = float(os.getenv("JOB_BACKEND_TIMEOUT", "90"))
DEFAULT_RESULT_LIMIT = int(os.getenv("JOB_RESULT_LIMIT", "60"))
JOB_REFRESH_INTERVAL = timedelta(seconds=int(os.getenv("JOB_REFRESH_INTERVAL_SECONDS", "900")))
RESUME_TEMPLATE_PATH = Path(os.getenv("RESUME_TEMPLATE_PATH", "2025.docx"))

def _backend_request(method: str, path: str, **kwargs) -> Optional[Dict[str, Any]]:
    url = f"{BACKEND_URL}{path}"
    try:
        response = requests.request(method, url, timeout=BACKEND_TIMEOUT, **kwargs)
        response.raise_for_status()
        try:
            return response.json()
        except ValueError as exc:
            st.error(f"Backend response parsing failed ({exc}).")
            return None
    except requests.RequestException as exc:
        st.warning(f"Backend unavailable ({exc}). Showing last cached results.", icon="⚠️")
        return None

def search_jobs_backend(payload: Dict[str, Any]) -> Dict[str, Any]:
    data = _backend_request("POST", "/jobs/search", json=payload)
    if data:
        st.session_state["jobs_cache"] = data.get("jobs", [])
        st.session_state["jobs_total"] = data.get("total", len(st.session_state["jobs_cache"]))
        return data
    cached = st.session_state.get("jobs_cache", [])
    return {"jobs": cached, "total": len(cached), "cached": True}

# ----------------------
# Helpers (backend + LLM wiring)
# ----------------------

def parse_lines(text: Optional[str]) -> List[str]:
    if not text:
        return []
    return [line.strip() for line in text.splitlines() if line.strip()]

def interpret_prompt(prompt: str) -> Dict[str, Any]:
    cache = st.session_state["prompt_cache"]
    prompt_key = prompt.strip().lower()
    if not prompt_key:
        return {}
    if prompt_key in cache:
        return cache[prompt_key]
    ner = _backend_request("POST", "/ner/extract", json={"text": prompt})
    filters: Dict[str, Any] = {}
    if ner:
        if ner.get("titles"):
            filters["query"] = ner["titles"][0]
        if ner.get("locations"):
            filters["location"] = ner["locations"][0]
        skills = ner.get("skills") or []
        if skills:
            filters["skills"] = skills[:4]
    else:
        # fallback heuristic: grab words after "in" for location
        lowered = prompt.lower()
        in_idx = lowered.find(" in ")
        if in_idx != -1:
            location_fragment = prompt[in_idx + 4 :]
            filters["location"] = location_fragment.strip().rstrip(".")
    cache[prompt_key] = filters
    return filters

def refresh_job_sources(force: bool = False) -> bool:
    """Refresh backend job cache if TTL expired or force requested."""
    last_refresh: Optional[datetime] = st.session_state.get("last_refresh_ts")
    if last_refresh and last_refresh.tzinfo is None:
        # Backward compatibility for sessions created before UTC awareness.
        last_refresh = last_refresh.replace(tzinfo=UTC)
    if not force and last_refresh and (datetime.now(UTC) - last_refresh) < JOB_REFRESH_INTERVAL:
        return False
    with st.spinner("Scraping latest postings..."):
        response = _backend_request("POST", "/jobs/refresh")
    if response is None:
        return False
    st.session_state["last_refresh_ts"] = datetime.now(UTC)
    return True


def fetch_city_stats(top_n: int = 20) -> List[Dict[str, Any]]:
    """Fetch (and cache) aggregated job counts per city from the backend."""
    cache: Dict[int, List[Dict[str, Any]]] = st.session_state.setdefault("city_stats_cache", {})
    if top_n in cache:
        return cache[top_n]

    response = _backend_request("GET", "/jobs/stats/cities", params={"top_n": top_n})
    stats: List[Dict[str, Any]] = []
    if response:
        stats = response.get("stats", [])
    cache[top_n] = stats
    st.session_state["city_stats_cache"] = cache
    return stats


def render_city_map(stats: List[Dict[str, Any]], height: int = 520) -> None:
    """Render a folium-based map showing job counts per city."""
    try:
        import geopandas as gpd
        import folium
    except ImportError:
        st.info("Install geopandas + folium to view the map: pip install geopandas folium")
        return

    if not stats:
        st.info("No city stats available yet.")
        return

    df = pd.DataFrame(stats)
    if df.empty or not {"city", "count"} <= set(df.columns):
        st.info("City stats missing required fields.")
        return

    df["city_clean"] = df["city"].astype(str).str.strip().str.lower()

    def _load_city_shapes() -> Optional["gpd.GeoDataFrame"]:
        """Load Natural Earth cities with compatibility for GeoPandas 1.x removal."""
        env_path = os.getenv("NATURAL_EARTH_CITIES_PATH")
        candidate_files = []
        if env_path:
            candidate_files.append(Path(env_path))
        # Common local filenames (supports GeoJSON/GPKG/SHP) in data/ and data/<folder>/.
        for stem in ("naturalearth_cities", "ne_110m_populated_places"):
            for ext in (".gpkg", ".geojson", ".shp"):
                candidate_files.append(Path("data") / f"{stem}{ext}")
                candidate_files.append(Path("data") / stem / f"{stem}{ext}")
        for path in candidate_files:
            if path.exists():
                try:
                    return gpd.read_file(path)
                except Exception:
                    continue
        try:
            from geodatasets import get_path as gd_get_path

            return gpd.read_file(gd_get_path("naturalearth_cities"))
        except Exception:
            pass
        try:
            datasets = getattr(gpd, "datasets", None)
            if datasets and hasattr(datasets, "get_path"):
                return gpd.read_file(datasets.get_path("naturalearth_cities"))
        except Exception:
            pass
        return None

    city_shapes = _load_city_shapes()
    if city_shapes is None or city_shapes.empty:
        st.warning(
            "Could not load the base map data. Install `geodatasets` or set "
            "`NATURAL_EARTH_CITIES_PATH` to a local Natural Earth cities file "
            "(GeoJSON/GPKG/SHP). Files in `data/` or `data/<folder>/` named "
            "`naturalearth_cities` or `ne_110m_populated_places` are auto-detected."
        )
        return
    name_col = None
    for candidate in ("name", "NAME", "Name"):
        if candidate in city_shapes.columns:
            name_col = candidate
            break
    if name_col is None:
        st.warning("Base map file is missing a city name column.")
        return
    city_shapes["city_clean"] = city_shapes[name_col].astype(str).str.strip().str.lower()

    merged = df.merge(city_shapes[["city_clean", "geometry"]], on="city_clean", how="left")
    matched = merged.dropna(subset=["geometry"])
    if matched.empty:
        st.warning("Could not align any city names to the base map dataset.")
        return

    matched = gpd.GeoDataFrame(matched, geometry="geometry", crs=city_shapes.crs)
    matched["lat"] = matched.geometry.y
    matched["lon"] = matched.geometry.x
    center = [float(matched["lat"].mean()), float(matched["lon"].mean())]
    max_count = matched["count"].max()

    m = folium.Map(location=center, zoom_start=2, tiles="CartoDB positron")
    for row in matched.itertuples():
        radius = 6
        if max_count and max_count > 0:
            radius = 4 + (row.count / max_count) * 10
        folium.CircleMarker(
            location=[row.lat, row.lon],
            radius=radius,
            color="#1d4ed8",
            weight=1,
            fill=True,
            fill_color="#3b82f6",
            fill_opacity=0.65,
            tooltip=f"{row.city} — {row.count} roles",
            popup=f"{row.city}: {row.count} roles",
        ).add_to(m)

    components.html(m._repr_html_(), height=height)

    missing = merged["geometry"].isna().sum()
    if missing:
        st.caption(f"Skipped {int(missing)} cities not found in the base map dataset.")


def job_to_context(job: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "job_id": job.get("id"),
        "title": job.get("title"),
        "company": job.get("company"),
        "location": job.get("location"),
        "description": job.get("description"),
        "requirements": job.get("requirements", []),
        "tags": job.get("tags", []),
        "salary": job.get("salary"),
        "workplace_type": job.get("workplace_type") or job.get("remote"),
        "job_type": job.get("job_type") or job.get("type"),
    }

def ensure_job_id(job: Dict[str, Any]) -> str:
    """Guarantee every job dict carries a stable identifier."""
    for key in ("id", "job_id", "posting_id", "slug"):
        value = job.get(key)
        if value:
            job["id"] = str(value)
            return job["id"]
    parts = [job.get("title"), job.get("company"), job.get("location")]
    fallback = " | ".join(part.strip() for part in parts if isinstance(part, str) and part.strip())
    if fallback:
        job["id"] = fallback
        return fallback
    serialized = json.dumps(job, sort_keys=True, default=str)
    digest = hashlib.sha1(serialized.encode("utf-8")).hexdigest()[:12]
    identifier = f"job-{digest}"
    job["id"] = identifier
    return identifier

def job_dom_id(job_id: str) -> str:
    """Convert arbitrary job IDs into DOM-safe fragments for anchoring/scroll."""
    if not job_id:
        return "job"
    return re.sub(r"[^a-zA-Z0-9_-]", "-", job_id)

def truncate_text(text: str, max_lines: int = 4, width: int = 90) -> str:
    if not text:
        return ""
    wrapped = textwrap.wrap(text.strip(), width=width)
    if len(wrapped) > max_lines:
        wrapped = wrapped[:max_lines]
        wrapped[-1] = wrapped[-1].rstrip(". ") + "..."
    return "\n".join(wrapped)

def trim_requirements(reqs: Optional[List[str]], max_items: int = 4, width: int = 90) -> List[str]:
    if not reqs:
        return []
    trimmed = []
    for req in reqs[:max_items]:
        text = str(req).strip()
        if not text:
            continue
        wrapped = textwrap.shorten(text, width=width, placeholder="...")
        trimmed.append(wrapped)
    return trimmed


def coerce_float(value: Any, default: float = 0.0) -> float:
    """Safely convert arbitrary user input into a float."""
    if value is None:
        return float(default)
    if isinstance(value, bool):
        return float(default)
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, str):
        cleaned = value.replace(",", "").strip()
        if not cleaned:
            return float(default)
        try:
            return float(cleaned)
        except ValueError:
            return float(default)
    try:
        return float(value)
    except (TypeError, ValueError):
        return float(default)


def coerce_int(value: Any, default: int = 0) -> int:
    """Safely convert to int without raising on bad input."""
    coerced = coerce_float(value, default=float(default))
    try:
        return int(coerced)
    except (TypeError, ValueError):
        return int(default)


def normalize_str_list(values: Optional[Iterable[Any]]) -> List[str]:
    """Return a list of clean strings from arbitrary iterables."""
    normalized: List[str] = []
    if not values:
        return normalized
    for value in values:
        if value is None:
            continue
        text = str(value).strip()
        if text:
            normalized.append(text)
    return normalized


@contextmanager
def job_progress(message: str, placeholder: Optional[Any] = None):
    """Render a localized progress indicator."""
    if placeholder is None:
        with st.spinner(message):
            yield
        return
    placeholder.info(message, icon="⏳")
    try:
        yield
    finally:
        placeholder.empty()

def _markdown_to_docx_bytes(content: str, title: str, template_path: Optional[Path] = None) -> bytes:
    """Convert Markdown-like text to DOCX; optionally seed from a template for consistent styling."""
    using_template = bool(template_path and template_path.exists())
    doc = Document(str(template_path)) if using_template else Document()
    if using_template:
        # Strip placeholder content from the template while keeping its styles and sections.
        body = doc._element.body  # noqa: SLF001 - direct access to preserve styles
        for child in list(body):
            body.remove(child)
    else:
        _apply_default_styles(doc)
    doc.core_properties.title = title
    preserve_template_formatting = bool(template_path and template_path.exists())
    try:
        bullet_style = doc.styles["List Bullet"]
    except KeyError:
        bullet_style = None

    for line in content.splitlines():
        stripped = line.rstrip()
        if not stripped:
            doc.add_paragraph("")
            continue
        if stripped.startswith("#"):
            text = stripped.lstrip("#").strip()
            # When using a template, prefer its heading style for consistent spacing/weight.
            if preserve_template_formatting:
                para = doc.add_paragraph(text or title)
                for candidate in ("Heading 2", "Heading 1"):
                    try:
                        para.style = doc.styles[candidate]
                        break
                    except KeyError:
                        continue
            else:
                level = len(stripped) - len(stripped.lstrip("#"))
                heading_level = min(max(level, 1), 4)
                try:
                    heading = doc.add_heading(text or title, heading_level)
                    if heading_level == 1 and "Heading 1" in doc.styles:
                        heading.style = doc.styles["Heading 1"]
                except KeyError:
                    para = doc.add_paragraph()
                    run = para.add_run(text or title)
                    run.bold = True
            continue
        if stripped.startswith(("- ", "* ", "• ")):
            para = doc.add_paragraph(stripped[2:].strip(), style=bullet_style or None)
            if preserve_template_formatting and para.style is None:
                try:
                    para.style = doc.styles["List Bullet"]
                except KeyError:
                    pass
            continue
        para = doc.add_paragraph(stripped)
        if preserve_template_formatting:
            try:
                para.style = doc.styles["Normal"]
            except KeyError:
                pass

    buffer = BytesIO()
    doc.save(buffer)
    buffer.seek(0)
    return buffer.read()
def restore_scroll_to_job():
    """If a job ID was stored from a button click, scroll back to it after rerun."""
    target = st.session_state.pop("scroll_to_job", None)
    if not target:
        return
    st.markdown(
        f"""
        <script>
        const scrollToTarget = () => {{
          const el = document.getElementById("job-{target}");
          if (el) {{
            el.scrollIntoView({{behavior: "auto", block: "start"}});
            return true;
          }}
          return false;
        }};
        if (!scrollToTarget()) {{
          let tries = 0;
          const timer = setInterval(() => {{
            if (scrollToTarget() || tries++ > 10) {{
              clearInterval(timer);
            }}
          }}, 120);
        }}
        </script>
        """,
        unsafe_allow_html=True,
    )


@st.cache_data(show_spinner=False)
def text_to_docx_bytes(content: str, title: str) -> bytes:
    """Default DOCX builder used for cover letters (no external template)."""
    return _markdown_to_docx_bytes(content, title)


@st.cache_data(show_spinner=False)
def resume_docx_bytes(content: str, title: str) -> bytes:
    """DOCX builder for resumes that prefers the Harvard 2025 template when present."""
    return _markdown_to_docx_bytes(content, title, template_path=RESUME_TEMPLATE_PATH)

def _apply_default_styles(doc: Document) -> None:
    """Set a consistent DejaVu Serif base font and sensible heading sizes."""
    base_font_name = "DejaVu Serif"
    try:
        normal = doc.styles["Normal"]
        normal.font.name = base_font_name
        normal.font.size = Pt(11)
    except KeyError:
        normal = None
    for level, size in ((1, 14), (2, 12), (3, 12), (4, 12)):
        style_name = f"Heading {level}"
        if style_name in doc.styles:
            heading_style = doc.styles[style_name]
            heading_style.font.name = base_font_name
            heading_style.font.size = Pt(size)
            heading_style.font.bold = True

def profile_payload() -> Dict[str, Any]:
    """Assemble a sanitized profile dict expected by the backend writers."""
    p = st.session_state.profile
    experience_highlights = normalize_str_list(p.get("experience_highlights"))
    experience = experience_highlights or parse_lines(p.get("resume_text", ""))
    achievements = normalize_str_list(p.get("achievements"))
    education = normalize_str_list(p.get("education_entries"))
    skills = normalize_str_list(p.get("skills"))
    return {
        "name": p.get("name", ""),
        "email": p.get("email"),
        "phone": p.get("phone"),
        "linkedin": p.get("linkedin"),
        "portfolio": p.get("portfolio"),
        "summary": p.get("summary"),
        "location": p.get("location") or p.get("location_pref"),
        "years_experience": p.get("years_experience"),
        "skills": skills,
        "achievements": achievements,
        "experience": experience,
        "education": education,
        "resume_text": p.get("resume_text"),
    }

def generate_cover_letter_backend(job: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """Call backend API to obtain a cover letter for the current profile/job."""
    payload = {
        "profile": profile_payload(),
        "job": job_to_context(job),
        "tone": st.session_state.get("tone", "Professional"),
        "length": st.session_state.get("length", "Medium"),
    }
    return _backend_request("POST", "/documents/cover-letter", json=payload)

def generate_resume_backend(job: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """Call backend API to obtain a resume tailored to the job focus."""
    payload = {
        "profile": profile_payload(),
        "job": job_to_context(job),
        "focus_areas": job.get("tags", []),
        "include_projects": True,
    }
    return _backend_request("POST", "/documents/resume", json=payload)

def ensure_profile_ready() -> bool:
    """Return True if required profile fields are populated."""
    profile = st.session_state.profile
    if not profile.get("name") or not profile.get("email"):
        st.warning("Please complete your profile (name and email) in the sidebar before generating documents.")
        return False
    return True

def handle_cover_letter_action(
    job: Dict[str, Any],
    success_message: str = "Cover letter added to the Cover Letter tab.",
    progress_placeholder: Optional[Any] = None,
) -> None:
    """Trigger backend cover letter generation and store the response."""
    job_id = ensure_job_id(job)
    if not ensure_profile_ready():
        return
    with job_progress("Drafting cover letter with Qwen...", progress_placeholder):
        response = generate_cover_letter_backend(job)
    if not response:
        st.error("Cover letter generation failed. Please ensure the backend is running and try again.")
        return
    st.session_state.letters.insert(0, {
        "job_id": job_id,
        "title": job.get("title"),
        "company": job.get("company"),
        "text": response.get("text", ""),
        "model": response.get("model"),
        "created": datetime.now().isoformat(timespec='seconds'),
    })
    st.success(success_message)

def handle_resume_action(
    job: Dict[str, Any],
    success_message: str = "Resume draft added to the Tailored Resume tab.",
    progress_placeholder: Optional[Any] = None,
) -> None:
    """Trigger backend resume generation and store the response."""
    job_id = ensure_job_id(job)
    if not ensure_profile_ready():
        return
    with job_progress("Generating Harvard-format resume with Qwen...", progress_placeholder):
        response = generate_resume_backend(job)
    if not response:
        st.error("Resume generation failed. Please ensure the backend is running and try again.")
        return
    st.session_state.resumes.insert(0, {
        "job_id": job_id,
        "title": job.get("title"),
        "company": job.get("company"),
        "text": response.get("text", ""),
        "model": response.get("model"),
        "created": datetime.now().isoformat(timespec='seconds'),
    })
    st.success(success_message)


def render_document_tab(
    state_key: str,
    empty_message: str,
    text_button_label: str,
    text_extension: str,
    file_prefix: str,
    doc_title_suffix: str,
    duplicate_toast: str,
    render_markdown: bool = True,
    docx_factory: Optional[Callable[[str, str], bytes]] = None,
) -> None:
    """Shared renderer for cover letter and resume tabs."""
    items: List[Dict[str, Any]] = st.session_state.get(state_key, [])
    if not items:
        st.info(empty_message)
        return

    for idx, item in enumerate(items):
        title = item.get("title", "Untitled")
        company = item.get("company", "Company")
        created = item.get("created", "Unknown timestamp")
        text = item.get("text", "")
        job_id = item.get("job_id") or f"{state_key}-{idx}"
        with st.expander(f"{title} — {company} · {created}"):
            if render_markdown:
                st.markdown(text)
            else:
                st.code(text, language="markdown")
            docx_builder = docx_factory or text_to_docx_bytes
            docx_bytes = docx_builder(text, f"{title} {doc_title_suffix}")
            col1, col2, col3, col4 = st.columns([1, 1, 1, 1])
            with col1:
                st.download_button(
                    text_button_label,
                    data=text,
                    file_name=f"{file_prefix}_{job_id}.{text_extension}",
                    key=f"{state_key}_{text_extension}_{idx}",
                )
            with col2:
                st.download_button(
                    "Download .docx",
                    data=docx_bytes,
                    file_name=f"{file_prefix}_{job_id}.docx",
                    mime="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
                    key=f"{state_key}_docx_{idx}",
                )
            with col3:
                if st.button("Duplicate", key=f"{state_key}_dup_{idx}"):
                    st.session_state[state_key].insert(0, {
                        **item,
                        "created": datetime.now().isoformat(timespec='seconds'),
                    })
                    st.toast(duplicate_toast)
            with col4:
                if st.button("Delete", key=f"{state_key}_del_{idx}"):
                    del st.session_state[state_key][idx]
                    st.rerun()

# ----------------------
# App state
# ----------------------

def init_state():
    """Seed Streamlit session_state keys so downstream code can assume their presence."""
    st.session_state.setdefault("jobs_cache", [])
    st.session_state.setdefault("jobs_total", 0)
    st.session_state.setdefault("saved", {})          # job_id -> job dict
    st.session_state.setdefault("letters", [])        # list of {job_id, text, created}
    st.session_state.setdefault("last_search_payload", None)
    st.session_state.setdefault("last_search_result", None)
    st.session_state.setdefault("last_refresh_ts", None)
    st.session_state.setdefault("city_stats_cache", {})  # top_n -> stats list
    st.session_state.setdefault("profile", {
        "name": "",
        "email": "",
        "phone": "",
        "linkedin": "",
        "portfolio": "",
        "summary": "",
        "location": "",
        "skills": [],
        "location_pref": "",
        "salary_min": 0,
        "salary_max": 0,
        "work_auth": "—",
        "resume_text": "",
        "years_experience": 0.0,
        "achievements": [],
        "experience_highlights": [],
        "education_entries": [],
    })

init_state()
# ----------------------
# Persistence (local JSON)
# ----------------------
APP_DIR = Path.home() / ".jobfinder_ui"
APP_DIR.mkdir(parents=True, exist_ok=True)
STATE_FILE = APP_DIR / "state.json"
PERSIST_KEYS = ["profile", "saved", "letters", "resumes"]

def save_state():
    """Persist key sections of session state as JSON under the user's home folder."""
    data = {k: st.session_state.get(k) for k in PERSIST_KEYS}
    try:
        with STATE_FILE.open("w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
        st.toast("Saved locally", icon="💾")
    except Exception as e:
        st.warning(f"Could not save: {e}")

def load_state():
    """Restore persisted session_state if it exists (runs once per session)."""
    if st.session_state.get("_state_loaded"):
        return
    if not STATE_FILE.exists():
        st.session_state["_state_loaded"] = True
        return
    try:
        with STATE_FILE.open("r", encoding="utf-8") as f:
            data = json.load(f)
        for k in PERSIST_KEYS:
            if k in data:
                st.session_state[k] = data[k]
        st.toast("Loaded previous session", icon="📂")
    except Exception as e:
        st.warning(f"Could not load prior state: {e}")
    finally:
        st.session_state["_state_loaded"] = True

# Load persisted state on startup
load_state()



def render_job_card(job: Dict):
    """Render a single job card with metadata, requirements preview, and action buttons."""
    job_id = ensure_job_id(job)
    dom_id = job_dom_id(job_id)
    title = job.get("title", "Untitled Role")
    company = job.get("company", "Company Confidential")
    location = job.get("location")
    if not location:
        ner_locations = (job.get("ner") or {}).get("locations") or []
        location = ner_locations[0] if ner_locations else "Location not specified"
    location = location or "Location not specified"
    workplace = job.get("workplace_type") or job.get("remote") or "—"
    employment = job.get("job_type") or job.get("type") or "—"
    posted_raw = job.get("posted_at") or job.get("posted")
    try:
        if posted_raw:
            posted_label = datetime.fromisoformat(posted_raw.replace("Z", "+00:00")).strftime("%Y-%m-%d")
        else:
            posted_label = "—"
    except ValueError:
        posted_label = posted_raw or "—"
    salary_label = job.get("salary") or "Not listed"
    tags = job.get("tags") or job.get("skills") or []
    description = job.get("description", "")
    posting_url = job.get("url") or job.get("job_apply_url")
    desc_preview = truncate_text(description, max_lines=4, width=100)
    reqs = job.get("requirements") or []
    req_preview = trim_requirements(reqs, max_items=4, width=90)
    source = job.get("source", "external").replace("_", " ").title()

    with st.container():
        st.markdown(f"<div id='job-{dom_id}'></div>", unsafe_allow_html=True)
        st.markdown("<div class='job-card'>", unsafe_allow_html=True)
        c1, c2 = st.columns([0.75, 0.25])
        with c1:
            st.markdown(f"<div class='job-title'>{title}</div>", unsafe_allow_html=True)
            st.markdown(
                f"**{company}** · <span class='job-subtle'>{location} · {workplace} · {employment}</span>",
                unsafe_allow_html=True
            )
            st.markdown(
                f"<span class='small-muted'>Posted {posted_label} · Source: {source}</span>",
                unsafe_allow_html=True
            )
            st.write(desc_preview or "Description not provided.")
            if req_preview:
                st.markdown("**Key requirements**")
                st.markdown("\n".join([f"- {req}" for req in req_preview]))
            elif reqs:
                st.markdown("**Key requirements**")
                st.markdown("\n".join([f"- {req}" for req in trim_requirements(reqs, max_items=4, width=90)]))
            with st.expander("Full description & requirements"):
                st.write(description or "Description not provided.")
                if reqs:
                    st.markdown("**Full requirements**")
                    st.write("\n".join([f"• {r}" for r in reqs]))
                if job.get("job_requirements"):
                    st.markdown("**Additional details**")
                    st.write(job.get("job_requirements"))
            tag_line = " ".join([f"<span class='badge'>{t}</span>" for t in tags])
            st.markdown(tag_line, unsafe_allow_html=True)
        with c2:
            st.write("")
            st.write("")
            st.write("")
            st.markdown(f"**Salary**: {salary_label}")
            st.markdown(f"**Employment**: {employment}")
            st.markdown(f"**Work mode**: {workplace}")
            if posting_url:
                st.caption("Link available below")
            else:
                st.caption("No public link provided")

        st.markdown("<div class='btn-row'>", unsafe_allow_html=True)
        col_visit, col_a, col_b, col_c, col_d = st.columns([1,1,1,1,1])
        with col_visit:
            if posting_url:
                st.link_button("🔗 Visit Role", posting_url, help="Open the external job posting")
            else:
                st.caption("No public link")
        with col_a:
            if st.button("💾 Save", key=f"save_{job_id}"):
                st.session_state.saved[job_id] = job
                st.success("Saved to your list")
        with col_b:
            if st.button("📝 Generate Cover Letter", key=f"gen_{job_id}"):
                st.session_state["scroll_to_job"] = dom_id
                status_placeholder = st.empty()
                handle_cover_letter_action(job, progress_placeholder=status_placeholder)
        with col_c:
            if st.button("🎯 Generate CV", key=f"res_{job_id}"):
                st.session_state["scroll_to_job"] = dom_id
                status_placeholder = st.empty()
                handle_resume_action(job, progress_placeholder=status_placeholder)
        with col_d:
            if st.button("⭐ Shortlist", key=f"short_{job_id}"):
                st.session_state.saved[job_id] = job
                st.toast("Shortlisted", icon="⭐")
        st.markdown("</div>", unsafe_allow_html=True)
        st.markdown("</div>", unsafe_allow_html=True)


# ----------------------
# Sidebar: Applicant profile & filters
# ----------------------
with st.sidebar:
    st.header("Applicant Profile")

    p = st.session_state.profile
    p["name"] = st.text_input("Full name", p.get("name") or "")
    col1, col2 = st.columns(2)
    with col1:
        p["email"] = st.text_input("Email", p.get("email") or "")
    with col2:
        p["phone"] = st.text_input("Phone", p.get("phone") or "")
    p["linkedin"] = st.text_input("LinkedIn URL", p.get("linkedin") or "")
    p["portfolio"] = st.text_input("Portfolio/GitHub", p.get("portfolio") or "")
    p["summary"] = st.text_area(
        "1–2 sentence intro",
        p.get("summary") or "",
        height=70,
        placeholder="e.g., ML Engineer with 3+ years deploying models to production...",
    )
    p["location"] = st.text_input("Current city/state", p.get("location") or "")
    years_value = coerce_float(p.get("years_experience"), 0.0)
    p["years_experience"] = st.number_input("Years of experience", value=years_value, step=0.5, min_value=0.0)

    st.write("**Core Skills**")
    skills_text = st.text_input("Comma-separated", ", ".join(normalize_str_list(p.get("skills"))))
    p["skills"] = [s.strip() for s in skills_text.split(",") if s.strip()]

    st.write("**Upload Resume (text preferred)**")
    up = st.file_uploader("Upload .txt for best results (PDF/DOCX parsing TODO)", type=["txt","pdf","docx"], accept_multiple_files=False)
    if up is not None:
        try:
            text = up.read().decode("utf-8", errors="ignore")
            if text and len(text.split()) > 10:
                p["resume_text"] = text
                st.success("Resume text loaded into profile.")
            else:
                st.warning("Could not parse rich formats yet. Try a .txt export for now.")
        except Exception:
            st.warning("Parsing failed. Please upload a plain .txt for now.")

    st.write("**Resume (paste text)**")
    p["resume_text"] = st.text_area(
        "Paste resume text for now (parser TODO)",
        p.get("resume_text") or "",
        height=120,
    )
    st.write("**Key Achievements (one per line)**")
    achievements_text = st.text_area(
        "Achievements",
        "\n".join(normalize_str_list(p.get("achievements"))),
        height=90,
    )
    p["achievements"] = parse_lines(achievements_text)
    st.write("**Experience Highlights (bullet-friendly)**")
    exp_highlights_text = st.text_area(
        "Experience bullets",
        "\n".join(normalize_str_list(p.get("experience_highlights"))),
        height=110,
    )
    p["experience_highlights"] = parse_lines(exp_highlights_text)
    st.write("**Education Entries**")
    education_text = st.text_area(
        "Education details",
        "\n".join(normalize_str_list(p.get("education_entries"))),
        height=100,
        help="Example: Harvard University — ALM in Data Science, Expected 2026",
    )
    p["education_entries"] = parse_lines(education_text)

    st.divider()
    st.subheader("Job Preferences")
    p["location_pref"] = st.text_input("Preferred location(s)", p.get("location_pref") or "")
    c3, c4 = st.columns(2)
    with c3:
        salary_min_value = max(0, coerce_int(p.get("salary_min"), 0))
        p["salary_min"] = st.number_input("Min salary ($)", value=salary_min_value, step=1000, min_value=0)
    with c4:
        salary_max_value = max(0, coerce_int(p.get("salary_max"), 0))
        p["salary_max"] = st.number_input("Max salary ($)", value=salary_max_value, step=1000, min_value=0)
    wa_options = ["—", "US Citizen", "Green Card", "F-1 (CPT/OPT)", "H1-B", "Other"]
    wa_current = p.get("work_auth", "—")
    if wa_current not in wa_options:
        wa_current = "—"
    p["work_auth"] = st.selectbox("Work authorization", wa_options, index=wa_options.index(wa_current))

    st.divider()
    st.subheader("Letter Settings")
    tone_options = ["Professional", "Friendly", "Formal", "Confident"]
    current_tone = st.session_state.get("tone", tone_options[0])
    tone_index = tone_options.index(current_tone) if current_tone in tone_options else 0
    st.session_state["tone"] = st.selectbox("Tone", tone_options, index=tone_index)
    length_options = ["Short", "Medium", "Long"]
    current_length = st.session_state.get("length", length_options[1])
    length_index = length_options.index(current_length) if current_length in length_options else 1
    st.session_state["length"] = st.selectbox("Length", length_options, index=length_index)

    st.divider()
    if st.button("💾 Save everything"):
        save_state()

    st.caption("Document drafting powered by your local Qwen3:30B backend via Ollama.")


# ----------------------
# Main content
# ----------------------

st.title("🧭 Job Finder")

find_tab, saved_tab, letter_tab, resume_tab, history_tab = st.tabs([
    "Find Jobs", "Saved", "Cover Letter", "Tailored Resume", "History"
])

# ---------- Find Jobs Tab ----------
with find_tab:
    st.subheader("Search")
    q_col1, q_col2, q_col3, q_col4 = st.columns([3,2,2,2])
    query = q_col1.text_input("Keywords", placeholder="e.g., machine learning, React, data analyst")
    loc = q_col2.text_input("Location filter", placeholder="e.g., New York, Remote")
    type_ = q_col3.multiselect("Job Type", ["Full-time","Part-time","Contract","Internship"])
    remote_ = q_col4.multiselect("Work Mode", ["Onsite","Hybrid","Remote"])

    st.markdown("<hr class='sep' />", unsafe_allow_html=True)

    if st.button("🔄 Force refresh job feeds"):
        if refresh_job_sources(force=True):
            st.session_state["last_search_result"] = None
            st.success("Job sources refreshed. Run your search again to see the latest data.")
        else:
            st.info("Job cache was already up to date.")

    interpreted_filters: Dict[str, Any] = {}
    if query:
        interpreted_filters = interpret_prompt(query)
        if interpreted_filters:
            parts: List[str] = []
            if interpreted_filters.get("query"):
                parts.append(f"title → {interpreted_filters['query']}")
            if interpreted_filters.get("location"):
                parts.append(f"location → {interpreted_filters['location']}")
            if interpreted_filters.get("skills"):
                skills_preview = ", ".join(interpreted_filters["skills"])
                parts.append(f"skills → {skills_preview}")
            if parts:
                st.caption("Prompt understood as: " + " | ".join(parts))

    payload: Dict[str, Any] = {
        "limit": DEFAULT_RESULT_LIMIT,
        "offset": 0,
    }
    if query:
        payload["query"] = interpreted_filters.get("query") or query
    if loc:
        payload["location"] = loc
    elif interpreted_filters.get("location"):
        payload["location"] = interpreted_filters["location"]
    if type_:
        payload["job_type"] = type_
    if remote_:
        payload["workplace_type"] = remote_
    if interpreted_filters.get("skills"):
        payload["skills"] = interpreted_filters["skills"]

    last_payload = st.session_state.get("last_search_payload")
    payload_changed = last_payload != payload
    search_result = st.session_state.get("last_search_result")

    if payload_changed or search_result is None:
        refresh_job_sources()
        with st.spinner("Fetching live job results..."):
            search_result = search_jobs_backend(payload)
        st.session_state["last_search_payload"] = payload
        st.session_state["last_search_result"] = search_result
    else:
        search_result = st.session_state["last_search_result"]

    filtered = search_result.get("jobs", [])
    total_found = search_result.get("total", len(filtered))
    cached_flag = " (cached)" if search_result.get("cached") else ""
    st.caption(f"Showing {len(filtered)} of {total_found} results{cached_flag}")

    st.markdown("### 📍 Job map (offers by city)")
    map_top_n = st.slider(
        "Top cities to display",
        min_value=5,
        max_value=50,
        value=20,
        step=5,
        help="Uses the backend city stats (not limited to current filters).",
        key="city_map_top_n",
    )
    map_col, table_col = st.columns([3, 2])
    city_stats = fetch_city_stats(top_n=map_top_n)
    with map_col:
        render_city_map(city_stats)
    with table_col:
        if city_stats:
            stats_df = pd.DataFrame(city_stats)[["city", "count"]]
            st.dataframe(
                stats_df.rename(columns={"city": "City", "count": "Open roles"}),
                hide_index=True,
                width="stretch",
            )
        else:
            st.caption("City stats unavailable right now.")

    if not filtered:
        st.info("No jobs found for your criteria. Try adjusting keywords or filters.")

    for j in filtered:
        render_job_card(j)

# ---------- Saved Tab ----------
with saved_tab:
    st.subheader("Shortlisted / Saved Jobs")
    if not st.session_state.saved:
        st.info("No saved jobs yet. Click **Save** or **⭐ Shortlist** from the Find Jobs tab.")
    else:
        for jid, job in list(st.session_state.saved.items()):
            title = job.get("title", "Untitled Role")
            company = job.get("company", "Company Confidential")
            dom_id = job_dom_id(jid)
            st.markdown(f"<div id='job-{dom_id}'></div>", unsafe_allow_html=True)
            with st.expander(f"{title} — {company}"):
                st.write(truncate_text(job.get("description", ""), max_lines=6))
                reqs = job.get("requirements", [])
                if reqs:
                    st.markdown("**Requirements**")
                    st.write("\n".join([f"• {r}" for r in reqs]))
                meta_cols = st.columns(3)
                meta_cols[0].metric("Location", job.get("location", "N/A"))
                meta_cols[1].metric("Salary", job.get("salary", "Not listed"))
                meta_cols[2].metric("Source", job.get("source", "external"))
                if job.get("url") or job.get("job_apply_url"):
                    st.link_button("Open posting", job.get("url") or job.get("job_apply_url"))
                c1, c2, c3 = st.columns([1,1,1])
                with c1:
                    if st.button("Remove", key=f"rm_{jid}"):
                        st.session_state.saved.pop(jid, None)
                        st.rerun()
                with c2:
                    if st.button("Generate Cover Letter", key=f"draft_{jid}"):
                        st.session_state["scroll_to_job"] = dom_id
                        status_placeholder = st.empty()
                        handle_cover_letter_action(job, progress_placeholder=status_placeholder)
                with c3:
                    if st.button("Generate CV", key=f"draft_cv_{jid}"):
                        st.session_state["scroll_to_job"] = dom_id
                        status_placeholder = st.empty()
                        handle_resume_action(job, progress_placeholder=status_placeholder)

# ---------- Cover Letter Tab ----------
with letter_tab:
    st.subheader("Cover Letter Drafts")
    render_document_tab(
        state_key="letters",
        empty_message="No drafts yet. Use **Generate Letter** from a job card or the Saved tab.",
        text_button_label="Download .txt",
        text_extension="txt",
        file_prefix="cover_letter",
        doc_title_suffix="letter",
        duplicate_toast="Duplicated letter draft",
        render_markdown=True,
    )

# ---------- Tailored Resume Tab ----------
with resume_tab:
    st.subheader("Tailored Resume Drafts")
    render_document_tab(
        state_key="resumes",
        empty_message="No resume drafts yet. Use **🎯 Tailor Resume** from a job card or the Saved tab.",
        text_button_label="Download .md",
        text_extension="md",
        file_prefix="tailored_resume",
        doc_title_suffix="resume",
        duplicate_toast="Duplicated resume draft",
        render_markdown=True,
        docx_factory=resume_docx_bytes,
    )

# ---------- History Tab ----------
with history_tab:
    st.subheader("Activity History")
    if not (st.session_state.saved or st.session_state.letters):
        st.info("No activity yet. Start by searching for jobs.")
    else:
        st.write("**Saved Jobs**")
        for jid, job in st.session_state.saved.items():
            title = job.get("title", "Untitled")
            company = job.get("company", "Company")
            location = job.get("location", "N/A")
            st.write(f"• {title} — {company} ({location})")
        st.write("\n**Generated Letters**")
        for item in st.session_state.letters:
            st.write(f"• {item['title']} — {item['company']} · {item['created']}")

restore_scroll_to_job()
st.caption("Backend-connected job finder v1.0 — live data, Qwen summaries, and Harvard-formatted documents.")
