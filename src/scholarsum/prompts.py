from __future__ import annotations


GLOBAL_DRAFT_QUERY = (
    "Write a single-paragraph scientific abstract that clearly covers the paper's "
    "background, objective, methodology, main results, and implications. Keep it concise, "
    "academically styled, and faithful to the source."
)


ADAPTIVE_KEYWORD_PROMPT = """You generate a short retrieval query for scientific-paper summarization.

Task:
1. Read the current draft abstract and optional teacher feedback.
2. Produce a compact space-separated keyword query that will help retrieve factual entities, datasets, metrics, methods, and results from a knowledge graph.
3. Return only the query itself.

Current draft:
{draft}

Teacher feedback:
{feedback}
"""


GROUNDING_QUERY_TEMPLATE = """Refine the following scientific abstract draft using evidence retrieved from the paper knowledge graph.

Requirements:
- Output one single paragraph only.
- Preserve the draft's overall structure when it is already reasonable.
- Improve factual completeness with concrete methods, datasets, metrics, and findings when the retrieved context supports them.
- Fix inaccuracies, omissions, and weak logical flow highlighted by the teacher feedback.
- Keep the abstract concise and academically styled.

Current draft:
{draft}

Teacher feedback:
{feedback}
"""


TEACHER_SYSTEM_PROMPT = "You are a hyper-critical scientific abstract evaluator."


TEACHER_EVALUATION_TEMPLATE = """Role: Hyper-Critical Scientific Abstract Evaluation Expert with Extreme Academic Rigor

Objective: Conduct a comprehensive and precise evaluation of the scientific abstract.

Evaluation criteria:
1. The abstract should be a single coherent paragraph.
2. It should clearly cover background, objective, methodology, main results, and implications.
3. It should be faithful to the source paper and avoid unsupported claims.
4. It should align stylistically with strong human-written scientific abstracts.

Output format:
Precision Score: <integer from 0 to 100>
Improvement Suggestions:
- <actionable suggestion 1>
- <actionable suggestion 2>

Generated Abstract:
{summary}

Source Paper:
{document}

Reference Abstracts:
{references}
"""


MODERATE_REVISION_TEMPLATE = """Revise the abstract according to the evaluator feedback.

Requirements:
- Keep the output to one paragraph.
- Make focused, moderate changes rather than rewriting from scratch.
- Address each issue from the feedback when possible.

Current abstract:
{summary}

Evaluator feedback:
{feedback}
"""


MINOR_REVISION_TEMPLATE = """Polish the abstract for clarity, concision, and academic style.

Requirements:
- Keep all facts faithful to the source paper.
- Make only minor edits.
- Output one paragraph only.

Abstract:
{summary}

Evaluator feedback:
{feedback}
"""


def build_grounding_query(draft: str, feedback: str | None) -> str:
    return GROUNDING_QUERY_TEMPLATE.format(
        draft=draft.strip(),
        feedback=(feedback or "No teacher feedback is available. Focus on factual completeness and clear structure."),
    )


def build_keyword_prompt(draft: str, feedback: str | None) -> str:
    return ADAPTIVE_KEYWORD_PROMPT.format(
        draft=draft.strip(),
        feedback=(feedback or "No teacher feedback is available."),
    )


def build_teacher_prompt(summary: str, document: str, references: str) -> str:
    return TEACHER_EVALUATION_TEMPLATE.format(
        summary=summary.strip(),
        document=document.strip(),
        references=references.strip() if references.strip() else "N/A",
    )
