"""Matching engine combining lexical and semantic similarity."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from typing import Dict, List

from sentence_transformers import SentenceTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from preprocessor import clean_text, extract_noun_phrases, extract_skills


@dataclass
class MatchResult:
    """Structured output passed from the engine to the UI and benchmark."""

    keyword_score: float
    semantic_score: float
    final_score: float
    jd_skills: List[str]
    resume_skills: List[str]
    matched_skills: List[str]
    missing_skills: List[Dict[str, float]]
    jd_domains: List[str]
    resume_domains: List[str]


@lru_cache(maxsize=1)
def load_semantic_model() -> SentenceTransformer:
    """Load the sentence-transformer once for app responsiveness."""
    return SentenceTransformer("all-MiniLM-L6-v2")


def compute_keyword_score(job_description: str, resume_text: str) -> tuple[float, TfidfVectorizer]:
    """Compare texts using TF-IDF to capture shared explicit keywords."""
    vectorizer = TfidfVectorizer(ngram_range=(1, 2), stop_words="english")
    tfidf_matrix = vectorizer.fit_transform([clean_text(job_description), clean_text(resume_text)])
    score = cosine_similarity(tfidf_matrix[0:1], tfidf_matrix[1:2])[0][0]
    return float(score), vectorizer


def compute_semantic_score(job_description: str, resume_text: str) -> float:
    """Compare meaning-level similarity with transformer embeddings."""
    embeddings = load_semantic_model().encode(
        [job_description, resume_text],
        convert_to_numpy=True,
        normalize_embeddings=True,
    )
    score = cosine_similarity([embeddings[0]], [embeddings[1]])[0][0]
    return float(score)


def rank_missing_skills(
    jd_skills: List[str],
    resume_skills: List[str],
    vectorizer: TfidfVectorizer,
) -> List[Dict[str, float]]:
    """Rank JD skills missing from the resume using JD-side TF-IDF signal."""
    missing = set(jd_skills) - set(resume_skills)
    feature_names = vectorizer.get_feature_names_out()
    idf_lookup = {term: float(weight) for term, weight in zip(feature_names, vectorizer.idf_)}
    ranked: List[Dict[str, float]] = []
    for skill in missing:
        weight = sum(idf_lookup.get(token, 0.0) for token in skill.split()) / max(len(skill.split()), 1)
        ranked.append({"skill": skill, "importance": round(weight, 3)})
    return sorted(ranked, key=lambda item: item["importance"], reverse=True)


def match_resume_to_job(job_description: str, resume_text: str) -> MatchResult:
    """Run both matching methods and build the combined result payload."""
    keyword_score, vectorizer = compute_keyword_score(job_description, resume_text)
    semantic_score = compute_semantic_score(job_description, resume_text)
    jd_skills = extract_skills(job_description)
    resume_skills = extract_skills(resume_text)
    matched_skills = sorted(set(jd_skills) & set(resume_skills))
    missing_skills = rank_missing_skills(jd_skills, resume_skills, vectorizer)
    final_score = (0.4 * keyword_score) + (0.6 * semantic_score)
    return MatchResult(
        keyword_score=round(keyword_score * 100, 1),
        semantic_score=round(semantic_score * 100, 1),
        final_score=round(final_score * 100, 1),
        jd_skills=jd_skills,
        resume_skills=resume_skills,
        matched_skills=matched_skills,
        missing_skills=missing_skills,
        jd_domains=extract_noun_phrases(job_description),
        resume_domains=extract_noun_phrases(resume_text),
    )
