"""Text cleaning and NLP extraction utilities for RoleMatchr."""

from __future__ import annotations

import re
from functools import lru_cache
from typing import Dict, Iterable, List, Set

import spacy

from skills_db import CURATED_SKILLS, SKILL_ALIASES


CONTRACTIONS: Dict[str, str] = {
    "can't": "cannot",
    "won't": "will not",
    "n't": " not",
    "'re": " are",
    "'s": " is",
    "'d": " would",
    "'ll": " will",
    "'t": " not",
    "'ve": " have",
    "'m": " am",
}


@lru_cache(maxsize=1)
def load_nlp() -> spacy.language.Language:
    """Load spaCy once so Streamlit reruns stay fast enough."""
    try:
        return spacy.load("en_core_web_sm")
    except OSError as exc:
        msg = "spaCy model 'en_core_web_sm' is required. Run: python -m spacy download en_core_web_sm"
        raise RuntimeError(msg) from exc


def expand_contractions(text: str) -> str:
    """Expand a small set of common contractions for better normalization."""
    expanded = text
    for short_form, long_form in CONTRACTIONS.items():
        expanded = re.sub(short_form, long_form, expanded, flags=re.IGNORECASE)
    return expanded


def clean_text(text: str) -> str:
    """Normalize spacing and punctuation while preserving symbols common in skills."""
    text = expand_contractions(text.lower())
    text = re.sub(r"[^a-z0-9\+\#\./\-\s]", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def normalize_skill(skill: str) -> str:
    """Map aliases and variants into one canonical skill name."""
    normalized = clean_text(skill)
    return SKILL_ALIASES.get(normalized, normalized)


def _scan_curated_skills(cleaned_text: str) -> Set[str]:
    matches: Set[str] = set()
    for skill in CURATED_SKILLS:
        pattern = rf"(?<!\w){re.escape(skill)}(?!\w)"
        if re.search(pattern, cleaned_text):
            matches.add(skill)
    for alias, canonical in SKILL_ALIASES.items():
        pattern = rf"(?<!\w){re.escape(alias)}(?!\w)"
        if re.search(pattern, cleaned_text):
            matches.add(canonical)
    return matches


def extract_noun_phrases(text: str) -> List[str]:
    """Pull likely role and domain phrases using spaCy noun chunks."""
    doc = load_nlp()(clean_text(text))
    phrases = {chunk.text.strip() for chunk in doc.noun_chunks if 2 <= len(chunk.text.split()) <= 4}
    return sorted(phrases)


def lemmatize_keywords(text: str) -> List[str]:
    """Lemmatize content words to support keyword comparison."""
    doc = load_nlp()(clean_text(text))
    lemmas = [
        token.lemma_
        for token in doc
        if token.is_alpha and not token.is_stop and len(token.lemma_) > 2
    ]
    return lemmas


def extract_skills(text: str) -> List[str]:
    """Combine curated matching with light entity-driven recovery."""
    cleaned_text = clean_text(text)
    doc = load_nlp()(cleaned_text)
    skills = _scan_curated_skills(cleaned_text)
    entity_like_terms = [
        ent.text
        for ent in doc.ents
        if ent.label_ in {"ORG", "PRODUCT", "WORK_OF_ART", "NORP"}
    ]
    for term in entity_like_terms:
        normalized = normalize_skill(term)
        if normalized in CURATED_SKILLS:
            skills.add(normalized)
    for noun_phrase in extract_noun_phrases(cleaned_text):
        normalized = normalize_skill(noun_phrase)
        if normalized in CURATED_SKILLS:
            skills.add(normalized)
    return sorted(skills)


def extract_action_verbs(text: str, allowed_verbs: Iterable[str]) -> List[str]:
    """Find action verbs present in the text from a controlled vocabulary."""
    lemmas = set(lemmatize_keywords(text))
    return sorted(verb for verb in allowed_verbs if verb in lemmas)
