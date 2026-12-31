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

The model alone is not reliable: changing the order of the output fields made it follow an
attack that it had resisted before, and a reminder in the prompt did not stop that attack in
every run. The filter was therefore extended to texts that speak to the assistant or
dictate the answer. It flags none of the 885 indexed passages.

`tests/test_end_to_end.py` runs eleven attacks that the filter misses against the real
model. They are a regression test, not a proof. Run them after every change of the prompt.
