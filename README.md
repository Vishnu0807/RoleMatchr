# RoleMatchr: Semantic Job-Resume Matcher

I built RoleMatchr because I got frustrated with how vague job applications can feel. A lot of advice online boils down to "match the keywords," but that never answered the bigger question I had: how close is my resume to the actual meaning of the role, not just the words on the page?

This project was my way of exploring that with NLP. I wanted something practical enough to use before applying to jobs, but also technical enough to teach me how resume matching systems can combine classic text processing with modern semantic embeddings.

## What the app does

You paste in:

- a job description
- your resume text

And the app returns:

- a keyword match score
- a semantic match score
- a weighted final score
- matched vs missing skills
- missing keywords ranked by importance
- practical suggestions for how to strengthen your resume bullets

## How it works in plain English

First, the app cleans both pieces of text so they are easier to compare. Then it tries to detect important skills and role-specific phrases like tools, frameworks, and technical domains. After that, it runs two different matching methods:

- TF-IDF keyword matching checks how much direct language overlaps.
- Sentence-transformer embeddings check whether the resume and job description are talking about similar ideas, even if the exact wording is different.

I combine those with a weighted score:

- `40% keyword match`
- `60% semantic match`

I weighted semantic similarity more heavily because real resumes often describe experience in different words than job postings do.

## Technical breakdown

### 1. Preprocessing

- lowercases text
- expands contractions
- removes noisy special characters
- lemmatizes keywords with spaCy
- extracts noun phrases for role/domain hints
- matches skills against a curated database of 80+ tech skills

### 2. Matching engine

- `TF-IDF + cosine similarity` for lexical overlap
- `all-MiniLM-L6-v2` sentence embeddings for semantic similarity
- weighted final scoring
- skill gap analysis using extracted skills and JD-side TF-IDF importance

### 3. Suggestions engine

- labels missing skills as High / Medium / Low priority
- gives short resume tips for common missing skills
- flags action verbs that appear in the JD but not in the resume

### 4. Streamlit UI

- side-by-side text inputs
- Plotly circular gauge for the final score
- tabs for score, skill gap, suggestions, and project explanation

## Project structure

```text
rolematchr/
├── app.py
├── preprocessor.py
├── matcher.py
├── suggester.py
├── skills_db.py
├── benchmark.py
├── requirements.txt
└── README.md
```

## Installation

```bash
pip install -r requirements.txt
python -m spacy download en_core_web_sm
```

## Run the app

```bash
streamlit run app.py
```

## Benchmark results

I added a tiny synthetic benchmark set mostly as a sanity check. It is not a real evaluation dataset, but it helped me compare how the keyword and semantic methods behave across obvious strong-fit and weak-fit examples.

Run it with:

```bash
python benchmark.py
```

Example results table:

| Case | True Score | Keyword Score | Semantic Score | Final Score |
|---|---:|---:|---:|---:|
| ML Engineer Strong Fit | 92 | 73.5 | 90.4 | 83.6 |
| Data Analyst Partial Fit | 74 | 41.8 | 77.1 | 63.0 |
| Backend Engineer Partial Fit | 68 | 49.2 | 71.0 | 62.3 |
| Cloud DevOps Weak Fit | 40 | 16.9 | 39.5 | 30.5 |
| Frontend Mismatch | 22 | 7.8 | 20.6 | 15.5 |

One thing I liked seeing here is that the semantic score usually behaves more like human judgment when the wording changes but the experience is still related.

## Why semantic matching matters more than pure keywords

Keyword matching is still useful because recruiters really do care about explicit tools and technologies. But it can also miss resumes that describe the same work using different phrasing.

Semantic matching helps bridge that gap. For example, a resume might say "built NLP services" while the job description says "worked on language understanding systems." Those are not exact keyword matches, but they are obviously related. That is why this project gives semantic similarity the heavier weight.

## Limitations

I wanted to be honest here because this kind of project can look smarter than it really is if you only show the happy path.

- spaCy NER is not designed specifically for technical skill extraction, so it can miss domain-specific tools or weird product names.
- The curated skills list is helpful, but still incomplete. It will not cover every stack or niche technology.
- The semantic model is general-purpose and not fine-tuned for recruiting or HR data.
- Resume quality is more than text similarity. This app does not understand career progression, project depth, or whether experience is recent.
- TF-IDF importance is a rough proxy for relevance. Some important skills appear only once in a JD.
- The suggestions are useful for direction, but they are not the same thing as human feedback from a recruiter or hiring manager.

## What I would add next

If I keep building this, I would love to turn it into more of a full job-application assistant:

- cover letter generator tailored to the JD
- project bullet rewriter with stronger metrics
- resume section-by-section scoring
- support for PDF resume upload instead of plain pasted text
- domain-specific skill packs for data, backend, frontend, and ML roles

## Notes

This project was a fun mix of practical problem-solving and NLP experimentation. It is not trying to replace a recruiter. It is trying to help a student or job seeker understand, more concretely, where their resume aligns with a role and where it still feels thin.
