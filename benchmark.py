"""Benchmark RoleMatchr on a small synthetic evaluation set."""

from __future__ import annotations

from dataclasses import dataclass
from typing import List

import pandas as pd

from matcher import match_resume_to_job


@dataclass
class BenchmarkCase:
    """Synthetic case for quick sanity checking."""

    name: str
    resume_text: str
    job_description: str
    true_match_score: int


def build_cases() -> List[BenchmarkCase]:
    """Create a tiny evaluation set with obvious good and bad matches."""
    return [
        BenchmarkCase(
            name="ML Engineer Strong Fit",
            true_match_score=92,
            job_description="We need a Python machine learning engineer with TensorFlow, SQL, Docker, AWS, NLP, and FastAPI experience.",
            resume_text="Built Python NLP services with FastAPI, trained TensorFlow models, wrote SQL pipelines, and deployed Docker workloads on AWS.",
        ),
        BenchmarkCase(
            name="Data Analyst Partial Fit",
            true_match_score=74,
            job_description="Looking for a data analyst skilled in SQL, Tableau, Excel, Python, and stakeholder communication.",
            resume_text="Analyzed reporting data in Python and Excel, created dashboards in Power BI, and partnered with product managers.",
        ),
        BenchmarkCase(
            name="Backend Engineer Partial Fit",
            true_match_score=68,
            job_description="Backend engineer role requiring Java, Spring Boot, PostgreSQL, Docker, CI/CD, and microservices.",
            resume_text="Developed REST APIs in Java, used PostgreSQL and Docker daily, and contributed to Jenkins pipelines.",
        ),
        BenchmarkCase(
            name="Cloud DevOps Weak Fit",
            true_match_score=40,
            job_description="DevOps engineer needed with Kubernetes, Terraform, AWS, GitHub Actions, Linux, and monitoring experience.",
            resume_text="Software engineer with Python, Flask, SQL, and basic Docker knowledge from coursework projects.",
        ),
        BenchmarkCase(
            name="Frontend Mismatch",
            true_match_score=22,
            job_description="Frontend React developer with TypeScript, Next.js, CSS, GraphQL, and design system experience.",
            resume_text="Data engineer focused on Spark, Airflow, Kafka, SQL, and ETL pipelines in Azure.",
        ),
    ]


def run_benchmark() -> pd.DataFrame:
    """Evaluate both matching methods and print a concise comparison table."""
    rows = []
    for case in build_cases():
        result = match_resume_to_job(case.job_description, case.resume_text)
        rows.append(
            {
                "Case": case.name,
                "True Score": case.true_match_score,
                "Keyword Score": result.keyword_score,
                "Semantic Score": result.semantic_score,
                "Final Score": result.final_score,
            }
        )
    frame = pd.DataFrame(rows)
    print(frame.to_markdown(index=False))
    return frame


if __name__ == "__main__":
    run_benchmark()
