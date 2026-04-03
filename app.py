"""Streamlit interface for RoleMatchr."""

from __future__ import annotations

from typing import List

import plotly.graph_objects as go
import streamlit as st

from matcher import MatchResult, match_resume_to_job
from suggester import build_skill_suggestions, missing_action_verbs


def build_gauge(score: float) -> go.Figure:
    """Create a clean score gauge for the overall match."""
    figure = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=score,
            number={"suffix": "%", "font": {"size": 38}},
            gauge={
                "axis": {"range": [0, 100]},
                "bar": {"color": "#1f77b4"},
                "steps": [
                    {"range": [0, 45], "color": "#f8d7da"},
                    {"range": [45, 75], "color": "#fff3cd"},
                    {"range": [75, 100], "color": "#d4edda"},
                ],
            },
            title={"text": "Overall Match"},
        )
    )
    figure.update_layout(height=320, margin=dict(l=20, r=20, t=60, b=20))
    return figure


def render_score_tab(result: MatchResult) -> None:
    """Render overall match scores and method comparison."""
    left_col, right_col = st.columns([1.2, 1])
    with left_col:
        st.plotly_chart(build_gauge(result.final_score), use_container_width=True)
    with right_col:
        st.metric("Keyword Match", f"{result.keyword_score}%")
        st.metric("Semantic Match", f"{result.semantic_score}%")
        st.info(
            "Keyword matching rewards exact overlap. Semantic matching goes further by comparing meaning, "
            "so it can catch related phrasing even when the exact words differ."
        )
        st.caption("Final score = 40% keyword similarity + 60% semantic similarity.")


def _priority_rank(priority: str) -> int:
    return {"High": 0, "Medium": 1, "Low": 2}.get(priority, 3)


def render_skill_gap_tab(result: MatchResult, suggestions: List[dict]) -> None:
    """Render matched and missing skills with easy visual scanning."""
    matched_col, missing_col = st.columns(2)
    with matched_col:
        st.subheader("Matched Skills")
        if result.matched_skills:
            for skill in result.matched_skills:
                st.markdown(f"✅ **{skill.title()}**")
        else:
            st.write("No strong skill overlap detected yet.")
    with missing_col:
        st.subheader("Missing Skills")
        if suggestions:
            ordered = sorted(
                suggestions,
                key=lambda row: (_priority_rank(row["priority"]), -float(row["importance"])),
            )
            for item in ordered:
                st.markdown(
                    f"❌ **{item['skill'].title()}**  \n"
                    f"Priority: `{item['priority']}` | Importance: `{item['importance']}`"
                )
        else:
            st.write("No major gaps crossed the importance threshold.")


def render_suggestions_tab(suggestions: List[dict], verbs: List[str]) -> None:
    """Render practical, resume-friendly improvement guidance."""
    st.subheader("Ranked Improvement Ideas")
    if suggestions:
        for item in suggestions:
            st.markdown(
                f"**{item['skill'].title()}**  \n"
                f"Priority: `{item['priority']}`  \n"
                f"How to demonstrate it: {item['tip']}"
            )
    else:
        st.write("Your resume already covers the most important extracted skills fairly well.")
    st.divider()
    st.subheader("Power Verbs Missing From Your Resume")
    st.write(", ".join(verbs) if verbs else "No obvious action-verb gap found from the curated list.")


def render_about_tab() -> None:
    """Explain the technical pipeline in portfolio-friendly language."""
    st.subheader("How RoleMatchr Works")
    st.markdown(
        """
        RoleMatchr mixes classic NLP with modern embeddings:

        - It cleans both texts, expands contractions, and normalizes wording.
        - spaCy is used for lemmatization, noun-phrase extraction, and light entity-aware recovery.
        - A curated skills database detects technologies like Python, Docker, FastAPI, TensorFlow, and many more.
        - TF-IDF + cosine similarity measures direct keyword overlap.
        - Sentence embeddings from `all-MiniLM-L6-v2` measure semantic similarity at the meaning level.
        - Missing skills are ranked by importance using JD-side TF-IDF signal, then turned into resume suggestions.
        """
    )


def main() -> None:
    """Run the Streamlit app."""
    st.set_page_config(page_title="RoleMatchr", page_icon="🎯", layout="wide")
    st.title("RoleMatchr: Semantic Job-Resume Matcher")
    st.caption("Compare your resume to a target role and get practical, NLP-driven feedback.")

    job_description = st.text_area("Paste Job Description", height=240, placeholder="Paste a job description here...")
    resume_text = st.text_area("Paste Your Resume", height=240, placeholder="Paste your resume text here...")

    if st.button("Analyze Match", type="primary"):
        if not job_description.strip() or not resume_text.strip():
            st.warning("Please add both a job description and resume text before analyzing.")
            return
        with st.spinner("Analyzing role fit..."):
            result = match_resume_to_job(job_description, resume_text)
            suggestions = build_skill_suggestions(job_description, result.missing_skills)
            verbs = missing_action_verbs(job_description, resume_text)
        score_tab, gap_tab, suggestion_tab, about_tab = st.tabs(
            ["Match Score", "Skill Gap", "Suggestions", "About"]
        )
        with score_tab:
            render_score_tab(result)
        with gap_tab:
            render_skill_gap_tab(result, suggestions)
        with suggestion_tab:
            render_suggestions_tab(suggestions, verbs)
        with about_tab:
            render_about_tab()


if __name__ == "__main__":
    main()
