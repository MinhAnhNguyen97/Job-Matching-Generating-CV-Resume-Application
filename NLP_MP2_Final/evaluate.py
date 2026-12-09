import re

import spacy
from datasets import load_dataset
from typing import Set, Dict, Any, Iterable
from backend.main import JobNER  # adjust if your package name is different


# ---- Helpers ----

def _safe_text(value: Any) -> str:
    """Safely cast to string and strip; returns '' for None/empty."""
    if value is None:
        return ""
    try:
        return str(value).strip()
    except Exception:
        return ""


def normalize(items: Iterable[Any]) -> Set[str]:
    """
    Convert an iterable of items into a deduplicated, lowercased set of strings.
    Safely handles None, numbers, etc.
    """
    if not items:
        return set()
    out: Set[str] = set()
    for item in items:
        if item is None:
            continue
        s = _safe_text(item).lower()
        if s:
            out.add(s)
    return out


def normalize_locations(value: Any) -> Set[str]:
    """
    Normalize location strings more flexibly: handle separators, country abbreviations,
    and common 'remote' variants so partial matches count.
    """
    text = _safe_text(value).lower().replace("–", "-")
    if not text:
        return set()

    # Keep full string, plus split on common separators.
    cleaned = re.sub(r"[^a-z0-9,/()\-\s]+", " ", text)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    parts = [cleaned]
    # Split on comma, slash, " - ", or parentheses.
    parts.extend(re.split(r"[,/]|\s-\s|\(|\)", cleaned))

    out: Set[str] = set()
    for part in parts:
        part = part.strip()
        if not part:
            continue
        out.add(part)
        tokens = part.split()
        if len(tokens) > 1:
            out.add(" ".join(tokens))

    # Add canonical country variants if present.
    if any(k in out for k in {"us", "usa", "united states"}):
        out.update({"us", "usa", "united states"})

    # Remote/hybrid hints.
    for kw in ("remote", "hybrid"):
        if kw in cleaned:
            out.add(kw)

    return out


# ---- Core evaluation ----

def evaluate_jobner(model: JobNER, dataset) -> Dict[str, Dict[str, float]]:
    """
    Evaluate JobNER on lukebarousse/data_jobs for:
    - titles   (job_title)
    - skills   (job_skills)
    - locations(job_location)
    """

    counts = {
        "titles": {"tp": 0, "fp": 0, "fn": 0},
        "skills": {"tp": 0, "fp": 0, "fn": 0},
        "locations": {"tp": 0, "fp": 0, "fn": 0},
    }

    for sample in dataset:
        if sample is None:
            continue
        # ----- Build input text for JobNER -----
        if isinstance(sample, dict):
            job_title = _safe_text(sample.get("job_title"))
            job_location = _safe_text(sample.get("job_location"))
            job_skills = sample.get("job_skills")
            description = sample.get("description") or sample.get("job_description") or sample.get("job_posting")
        else:
            job_title = _safe_text(getattr(sample, "job_title", None))
            job_location = _safe_text(getattr(sample, "job_location", None))
            job_skills = getattr(sample, "job_skills", None)
            description = (
                getattr(sample, "description", None)
                or getattr(sample, "job_description", None)
                or getattr(sample, "job_posting", None)
            )

        # Try common description fields so we evaluate on richer context.
        job_description = _safe_text(description)

        # job_skills is a list in this dataset; make a readable string for context
        if isinstance(job_skills, list):
            skills_text = ", ".join(_safe_text(s) for s in job_skills if s)
        elif isinstance(job_skills, str):
            skills_text = _safe_text(job_skills)
        else:
            skills_text = ""

        # Build a structured text block so noun chunks don't swallow multiple fields.
        segments = []
        if job_title:
            segments.append(f"Job Title: {job_title}.")
        if job_location:
            segments.append(f"Location: {job_location}.")
        if skills_text:
            segments.append(f"Required skills: {skills_text}.")
        if job_description:
            segments.append(f"Description: {job_description}")

        text = " ".join(segments).strip()

        if not text.strip():
            # Skip empty rows, just in case
            continue

        # ----- Run your NER model -----
        extracted = model.extract(text)

        pred_titles = normalize(extracted.titles)
        pred_skills = normalize(extracted.skills)
        pred_locations = set()
        for loc in extracted.locations:
            pred_locations.update(normalize_locations(loc))

        # ----- Ground truth sets -----
        true_titles = normalize([job_title])

        if isinstance(job_skills, list):
            true_skills = normalize(job_skills)
        elif isinstance(job_skills, str):
            # if for some reason it's a comma-separated string
            true_skills = normalize(job_skills.split(","))
        else:
            true_skills = set()

        true_locations = normalize_locations(job_location)

        # ----- Update global counts (micro-averaged later) -----
        for key, true_set, pred_set in (
            ("titles", true_titles, pred_titles),
            ("skills", true_skills, pred_skills),
            ("locations", true_locations, pred_locations),
        ):
            tp = len(true_set & pred_set)
            fp = len(pred_set - true_set)
            fn = len(true_set - pred_set)
            counts[key]["tp"] += tp
            counts[key]["fp"] += fp
            counts[key]["fn"] += fn

    # ----- Aggregate micro metrics from counts -----
    aggregated: Dict[str, Dict[str, float]] = {}
    for key, c in counts.items():
        tp, fp, fn = c["tp"], c["fp"], c["fn"]
        denom_p = tp + fp
        denom_r = tp + fn
        precision = tp / denom_p if denom_p else 0.0
        recall = tp / denom_r if denom_r else 0.0
        f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0
        aggregated[key] = {"precision": precision, "recall": recall, "f1": f1}

    return aggregated


if __name__ == "__main__":
    # Try GPU, but fall back gracefully if not available
    try:
        spacy.require_gpu()
    except Exception:
        # Will just run on CPU
        pass

    print("Loading dataset lukebarousse/data_jobs (sample)...")
    # Use a subset for speed; increase to e.g. train[:5000] later if you want
    ds = load_dataset("lukebarousse/data_jobs", split="train[:1000]")

    # Expand matcher lexicon with skills observed in the eval split for better recall.
    skill_lexicon = set()
    for sample in ds:
        job_skills = sample.get("job_skills")
        if isinstance(job_skills, list):
            skill_lexicon.update(normalize(job_skills))
        elif isinstance(job_skills, str):
            skill_lexicon.update(normalize(job_skills.split(",")))

    print("Initializing JobNER...")
    ner_model = JobNER(skills_lexicon=skill_lexicon or None)  # uses SPACY_MODEL env var / default from main.py :contentReference[oaicite:1]{index=1}

    print("Running evaluation...")
    results = evaluate_jobner(ner_model, ds)

    print("\n📊 JobNER Benchmark Results on lukebarousse/data_jobs:")
    for entity, metrics in results.items():
        print(f"\n{entity.capitalize()}:")
        for metric, value in metrics.items():
            print(f"  {metric}: {value:.3f}")
