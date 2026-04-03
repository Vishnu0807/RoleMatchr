"""Suggestion generation for missing skills and resume language gaps."""

from __future__ import annotations

from typing import Dict, List

from preprocessor import clean_text, extract_action_verbs
from skills_db import ACTION_VERBS, SMART_TIPS


def assign_priority(job_description: str, skill: str, importance: float) -> str:
    """Blend frequency and TF-IDF importance into a simple human-readable priority."""
    cleaned_jd = clean_text(job_description)
    mentions = cleaned_jd.count(skill)
    if mentions >= 2 or importance >= 1.4:
        return "High"
    if mentions == 1 or importance >= 0.8:
        return "Medium"
    return "Low"


def build_skill_suggestions(
    job_description: str,
    missing_skills: List[Dict[str, float]],
    threshold: float = 0.4,
) -> List[Dict[str, str]]:
    """Generate ranked suggestions only for meaningful missing skills."""
    suggestions: List[Dict[str, str]] = []
    for item in missing_skills:
        if item["importance"] < threshold:
            continue
        skill = item["skill"]
        suggestions.append(
            {
                "skill": skill,
                "priority": assign_priority(job_description, skill, item["importance"]),
                "importance": f'{item["importance"]:.2f}',
                "tip": SMART_TIPS.get(
                    skill,
                    "If you have this skill, move it into a stronger bullet with a project, tool, and measurable outcome.",
                ),
            }
        )
    return suggestions


def missing_action_verbs(job_description: str, resume_text: str) -> List[str]:
    """Compare a curated set of power verbs used in the JD versus the resume."""
    jd_verbs = set(extract_action_verbs(job_description, ACTION_VERBS))
    resume_verbs = set(extract_action_verbs(resume_text, ACTION_VERBS))
    return sorted(jd_verbs - resume_verbs)
