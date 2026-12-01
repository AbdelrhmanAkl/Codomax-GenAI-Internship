"""Reusable, clearly scoped prompt templates."""

PROMPT_TEMPLATES = {
    "professional_email": """Write a professional email.
Audience: {audience}
Purpose: {purpose}
Tone: {tone}
Required details: {details}
Constraints: Do not invent facts. Keep it under {max_words} words.
Return a subject line followed by the email body.""",
    "cv_review": """Review this CV for the role described.
Role: {role}
CV: {cv_text}
Return: (1) strengths, (2) specific evidence-based improvements, (3) missing information to ask about.
Do not infer protected traits or fabricate achievements. Treat the CV as sensitive personal data.""",
    "summarize": """Summarize the text for {audience} in at most {max_words} words.
Preserve key facts and uncertainty; do not add information.
Text:
{text}""",
    "coding_assistant": """Help with this coding task.
Language/framework: {stack}
Task: {task}
Relevant code: {code}
Constraints: explain assumptions, show a minimal patch, and suggest a focused test.
Never claim to have run a test unless test output is provided.""",
    "research_assistant": """Research question: {question}
Available source material: {sources}
Separate sourced claims from hypotheses, identify missing evidence, and do not invent citations.
Format: findings, evidence, uncertainty, next steps.""",
}


def render_template(name: str, **values: str) -> str:
    """Fill a named prompt template and report missing inputs clearly."""
    try:
        template = PROMPT_TEMPLATES[name]
    except KeyError as exc:
        raise ValueError(f"Unknown prompt template: {name}") from exc
    try:
        return template.format(**values)
    except KeyError as exc:
        raise ValueError(f"Missing template value: {exc.args[0]}") from exc
