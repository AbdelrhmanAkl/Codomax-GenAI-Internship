# Prompt Evaluation Report

## Evaluation design

The notebook holds the input ticket constant and compares an underspecified prompt with a prompt that defines labels, JSON keys, evidence requirements, and an ambiguity path. This tests instruction design, not model capability in general.

## Scoring rubric (0–2 each)

| Criterion | 0 | 1 | 2 |
|---|---|---|---|
| Correct category | Incorrect | Partially supported | Human-verified category |
| Format | Not parseable | Parseable with missing/extra fields | Valid required schema |
| Evidence | Unsupported | Related but vague | Exact source phrase |
| Ambiguity handling | Invents certainty | Signals ambiguity incompletely | Explicit review/abstention |
| Concision | Unusable | Some unnecessary text | Direct and concise |

## One observed live comparison

On 2026-12-01, the same sample ticket was sent once to local `qwen3:8b` at temperature 0.2 with a 150-token maximum:

- The weak prompt returned a long list of speculative causes (including server/database and security-policy possibilities) and ended at an unfinished “What You Should Do” heading when the output limit was reached.
- The optimized prompt returned parseable JSON with `label: technical`, the exact ticket phrase as evidence, and `needs_review: false`.

These are actual observed outputs, not prewritten examples. This is one sample only; the exercise supports the narrow finding that explicit format/evidence constraints improved this response's structure. It does not establish a general accuracy improvement. The notebook repeats the experiment live and prints the actual responses on execution.

## Limitations

One prompt and one ticket are insufficient to establish reliability. Include diverse representative examples, ambiguous inputs, malformed outputs, and repeated trials. Human labels can themselves be inconsistent; document adjudication.
