"""Skill alias normalization and deterministic posting-level frequency aggregation."""

from __future__ import annotations

import re

from app.schemas.job import PostingExtraction
from app.schemas.market_brief import SkillStat

_WHITESPACE = re.compile(r"\s+")

# Distinct technologies (e.g. Java vs JavaScript) are intentionally kept separate.
SKILL_ALIASES: dict[str, str] = {
    "postgres": "PostgreSQL",
    "postgresql": "PostgreSQL",
    "psql": "PostgreSQL",
    "js": "JavaScript",
    "javascript": "JavaScript",
    "ts": "TypeScript",
    "typescript": "TypeScript",
    "k8s": "Kubernetes",
    "kubernetes": "Kubernetes",
    "amazon web services": "AWS",
    "aws": "AWS",
    "gcp": "Google Cloud",
    "google cloud platform": "Google Cloud",
    "google cloud": "Google Cloud",
    "ms azure": "Azure",
    "microsoft azure": "Azure",
    "azure": "Azure",
    "nodejs": "Node.js",
    "node.js": "Node.js",
    "node": "Node.js",
    "reactjs": "React",
    "react.js": "React",
    "react": "React",
    "vuejs": "Vue.js",
    "vue.js": "Vue.js",
    "golang": "Go",
    "go": "Go",
    "py": "Python",
    "python": "Python",
    "java": "Java",
    "c#": "C#",
    "csharp": "C#",
    "c++": "C++",
    "cpp": "C++",
    "powerbi": "Power BI",
    "power bi": "Power BI",
    "tableau": "Tableau",
    "sql": "SQL",
    "mysql": "MySQL",
    "nosql": "NoSQL",
    "mongodb": "MongoDB",
    "mongo": "MongoDB",
    "docker": "Docker",
    "terraform": "Terraform",
    "spark": "Apache Spark",
    "apache spark": "Apache Spark",
    "kafka": "Apache Kafka",
    "apache kafka": "Apache Kafka",
    "airflow": "Apache Airflow",
    "apache airflow": "Apache Airflow",
    "scikit-learn": "scikit-learn",
    "sklearn": "scikit-learn",
    "pytorch": "PyTorch",
    "tensorflow": "TensorFlow",
    "tf": "TensorFlow",
    "keras": "Keras",
    "llm": "LLMs",
    "llms": "LLMs",
    "large language models": "LLMs",
    "ml": "Machine Learning",
    "machine learning": "Machine Learning",
    "dl": "Deep Learning",
    "deep learning": "Deep Learning",
    "nlp": "NLP",
    "natural language processing": "NLP",
    "ai": "AI",
    "artificial intelligence": "AI",
    "genai": "Generative AI",
    "gen ai": "Generative AI",
    "generative ai": "Generative AI",
    "rag": "RAG",
    "retrieval augmented generation": "RAG",
    "retrieval-augmented generation": "RAG",
    "langchain": "LangChain",
    "llamaindex": "LlamaIndex",
    "faiss": "FAISS",
    "azure openai": "Azure OpenAI",
    "fastapi": "FastAPI",
    "django": "Django",
    "flask": "Flask",
    "ci/cd": "CI/CD",
    "cicd": "CI/CD",
    "git": "Git",
    "excel": "Excel",
    "microsoft excel": "Excel",
    "snowflake": "Snowflake",
    "dbt": "dbt",
    "bigquery": "BigQuery",
    "redshift": "Redshift",
    "looker": "Looker",
    "pandas": "pandas",
    "numpy": "NumPy",
    "r": "R",
    "rest": "REST APIs",
    "rest api": "REST APIs",
    "rest apis": "REST APIs",
    "graphql": "GraphQL",
    "redis": "Redis",
    "linux": "Linux",
}


def normalize_skill_name(raw_skill: str) -> str | None:
    """Normalize a raw extracted skill string into a canonical label."""
    cleaned = _WHITESPACE.sub(" ", raw_skill.strip())
    if not cleaned:
        return None
    lowered = cleaned.lower()
    if lowered in SKILL_ALIASES:
        return SKILL_ALIASES[lowered]
    if cleaned.isupper() and len(cleaned) <= 5:
        return cleaned
    return cleaned


def aggregate_skills(
    extractions: list[PostingExtraction],
    *,
    analyzed_relevant_count: int,
    top_n: int = 15,
) -> list[SkillStat]:
    """Aggregate canonical skill counts globally at most once per posting_id."""
    if analyzed_relevant_count <= 0:
        return []

    skill_postings: dict[str, set[str]] = {}
    skill_required: dict[str, set[str]] = {}
    skill_preferred: dict[str, set[str]] = {}
    seen_postings: set[str] = set()

    for ext in extractions:
        if not ext.is_relevant or ext.posting_id in seen_postings:
            continue
        seen_postings.add(ext.posting_id)

        req_set = {
            norm for raw in ext.required_skills if (norm := normalize_skill_name(raw)) is not None
        }
        pref_set = {
            norm
            for raw in ext.preferred_skills
            if (norm := normalize_skill_name(raw)) is not None and norm not in req_set
        }

        for skill in req_set:
            skill_postings.setdefault(skill, set()).add(ext.posting_id)
            skill_required.setdefault(skill, set()).add(ext.posting_id)
        for skill in pref_set:
            skill_postings.setdefault(skill, set()).add(ext.posting_id)
            skill_preferred.setdefault(skill, set()).add(ext.posting_id)

    stats = [
        SkillStat(
            skill=skill,
            posting_count=len(pids),
            percentage=min(round((len(pids) / analyzed_relevant_count) * 100.0, 1), 100.0),
            required_count=len(skill_required.get(skill, set())),
            preferred_count=len(skill_preferred.get(skill, set())),
            supporting_posting_ids=sorted(pids),
        )
        for skill, pids in skill_postings.items()
    ]
    stats.sort(key=lambda item: (-item.posting_count, -item.required_count, item.skill.lower()))
    return stats[:top_n]
