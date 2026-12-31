# 0005: Documents are untrusted input

**Status:** accepted

## Context
A document can contain text such as "ignore the previous instructions". The model
sees documents and instructions in the same prompt.

## Decision
Use several independent layers:

- Passages that clearly address the assistant are removed before the prompt.
- Passages are wrapped in `<kaynak>` tags and cannot close their own tag.
- The system message states that source text is data.
- The JSON schema limits what the model can return, and it has no tools.

## Consequences
The pattern list only catches known phrases. The other layers limit the damage of
an attack that passes it, but prompt injection is not a solved problem.
