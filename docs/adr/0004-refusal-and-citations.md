# 0004: Structured answers and three refusal gates

**Status:** accepted

## Context
In a banking context a wrong answer is worse than no answer. Language models tend
to answer even when the sources do not help.

## Decision
The model returns JSON that must match a schema: `answerable` and a list of
claims, each with source numbers. Our own code then decides:

1. The best passage scores below a threshold: refuse without calling the model.
2. The model sets `answerable` to false: refuse.
3. No claim has a valid source number: refuse.

Claims with invented source numbers are removed from the answer.

The model writes the claims before `answerable`, so that it decides after collecting the
evidence. With the opposite order it sometimes returned `true` without any claim.

## Consequences
- An answer without a citation cannot reach the user.
- A valid number shows which passage was used, not that the claim is correct.
  Checking that would need a separate entailment model.
- The threshold is chosen on the `dev` questions, not on the test set.
