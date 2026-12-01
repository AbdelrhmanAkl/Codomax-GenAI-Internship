# Prompt Engineering Toolkit

Replace bracketed fields with task-specific information. Use only data you are permitted to share.

## Zero-shot

> Classify the support request as `billing`, `technical`, `account`, or `other`. Return one label only. Request: [text]

## Few-shot

> Categorize as `urgent` or `normal`. Examples: “Service is down for all users” → urgent; “Where can I update my profile photo?” → normal. For any other request, return the best label and one short reason. Request: [text]

## Role, context, and instructions

> You are a [role] assisting [audience]. Goal: [task]. Relevant context: [verified context]. Prioritize [criteria]. If information is missing, ask a question rather than inventing it.

## Constraints and structured JSON

> Extract only facts explicitly present in the input. Return valid JSON matching `{"category": "string", "priority": "low|medium|high", "evidence": ["string"], "needs_review": true}`. Use an empty evidence array when there is no support. Do not include markdown fences. Input: [text]

Validate machine-consumed JSON with a parser and schema; prompt wording alone cannot guarantee valid JSON.

## Summarization

> Summarize the source for [audience] in [length]. Preserve decisions, dates, and uncertainty. Separate facts from recommendations. Do not add information. Source: [text]

## Classification

> Assign one of [labels]. Apply these definitions: [definitions]. Return label, confidence as a qualitative word, and exact supporting phrase. If ambiguous, return `needs_review`. Text: [text]

## Content generation

> Draft [artifact] for [audience] to achieve [goal]. Tone: [tone]. Include [required elements]. Exclude [prohibited content]. Maximum [length]. Mark placeholders instead of inventing facts.

## Coding assistance and debugging

> Stack: [language/framework/version]. Expected behavior: [behavior]. Actual behavior/error: [reproduction and exact trace]. Relevant code: [minimal snippet]. Constraints: [compatibility/security]. Explain likely cause, propose a minimal patch, and provide a focused test. Do not claim execution unless test output is supplied.

## Research assistance

> Question: [question]. Use only these sources: [links/excerpts]. Return a claim/evidence table, distinguish direct evidence from inference, quote relevant source sections, and list gaps. Never invent citations.

## Professional email template

> Audience: [audience]. Purpose: [purpose]. Tone: [tone]. Required details: [details]. Maximum [word count]. Do not invent dates, commitments, or facts. Return subject and body.

## CV analysis template

> Role criteria: [criteria]. CV: [authorized text]. Identify evidence-based strengths, missing job-related evidence, and specific edits. Do not infer protected traits or fabricate achievements. Treat personal information as confidential and require human review.
