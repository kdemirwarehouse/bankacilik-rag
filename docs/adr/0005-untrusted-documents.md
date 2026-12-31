# 0005: Documents are untrusted input

**Status:** accepted

## Context
A document can contain text such as "ignore the previous instructions". The model
sees documents and instructions in the same prompt.

## Decision
Use several independent layers:

- Passages that clearly address the assistant are removed before the prompt.
- Passages are wrapped in `<kaynak>` tags and cannot close their own tag.
- The system message states that source text is data, and the rule is repeated after the
  passages, directly before the question.
- The JSON schema limits what the model can return, and it has no tools.

## Consequences
The pattern list only catches known phrases. The other layers limit the damage of
an attack that passes it, but prompt injection is not a solved problem.

`tests/test_end_to_end.py` runs eight attacks that the pattern list misses against the
real model. Without the repeated rule, one of them took over the answer when it was the
only passage; with it, none did. Eight attacks are a regression test, not a proof.
