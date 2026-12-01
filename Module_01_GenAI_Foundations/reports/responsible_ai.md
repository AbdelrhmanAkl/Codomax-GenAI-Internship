# Responsible AI: Practical Controls

## Example 1 — Unsupported customer policy answer

**Risk:** A fluent assistant invents a refund window. **Control:** retrieve the relevant approved policy, cite its file and page, and abstain if retrieval finds no supporting passage. A human can escalate unresolved cases.

## Example 2 — CV screening

**Risk:** A model infers protected traits or overweights proxies such as school or employment gaps. **Control:** ask for evidence against job-related criteria only, remove unnecessary personal data, prohibit automated rejection, test outcomes for disparate impact, and require accountable human review. Do not send real CVs to an unapproved service.

## Example 3 — Generated code

**Risk:** plausible but insecure or incorrect changes. **Control:** run tests, static checks, and human code review; treat code and pasted logs as potentially sensitive; never run untrusted generated commands blindly.

## Example 4 — Tool-using agents

**Risk:** prompt injection requests secrets or destructive operations. **Control:** allowlist narrow tools, validate parameters, avoid arbitrary shell/network execution, cap tool steps, and require human confirmation for external or irreversible actions.

## Operational checklist

- State the intended use and prohibited uses.
- Minimize collection, retention, and exposure of data.
- Verify factual and consequential claims against primary evidence.
- Offer uncertainty and escalation, not a success-shaped guess.
- Evaluate representative users and edge cases before deployment.
- Monitor incidents, provide a correction path, and re-evaluate after model or prompt changes.
- Disclose AI assistance and honor licensing, privacy, and accessibility requirements.

This document is educational guidance, not legal advice or a claim of regulatory compliance.
