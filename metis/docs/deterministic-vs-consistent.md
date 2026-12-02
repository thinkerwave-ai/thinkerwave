# Deterministic vs consistent

**You can't make an LLM deterministic. You can make it right, repeatable, and honest when it isn't sure.**

People search for "deterministic AI" because something in their pipeline broke: the same input gave a
refund on Monday and a refusal on Tuesday, or a model update quietly changed a classification. They want
the same input to give the same output, every time. It is a reasonable thing to want. It is not something
a language model, called through a hosted API, can promise.

## Why it cannot be promised

- **Temperature zero is not enough.** Many providers do not let you set it, or ignore it for some models.
  Even where you can, the arithmetic behind a large model runs across many chips in different orders, and
  tiny differences in the order change which word comes out when two are nearly tied.
- **The model behind the name changes.** Providers retire and update models. A name that worked in March
  may be a different network in June.
- **Your own input changes.** A retrieved document, a timestamp, a different tool order: any of them can
  move the answer.

A vendor who tells you their LLM agent is deterministic is either describing a cache, or guessing.

## What you can do instead

Stop asking for sameness of text. Ask for three things you can measure:

1. **Right.** The answer matches what a person who knows the domain would say, on cases you have labelled.
2. **Repeatable.** Run the same case several times; the answer, not the wording, comes out the same.
   Metis reports this as "same answer every run", and "right in all k runs" (pass^k) for the stricter
   question of whether you could trust one run.
3. **Honest when unsure.** When the instruction does not single out one answer, the agent says
   `ESCALATE` and a person looks at it. An escalation costs a little. A confident wrong answer costs
   whatever the answer was used for.

## How Metis scores it

On every labelled case, an answer is **right** (+1), **wrong** (-1) or **escalated** (0).
Net is right minus wrong. Precision is right divided by right plus wrong, which is the number to watch
when wrong answers are expensive. Answers that differ only by case or spacing ("C7" and "c7 ") count as
the same answer. A reply that cannot be parsed, or that was cut off, is counted as escalated and flagged on
the card, never as wrong.

`metis check` runs every case several times, so you see consistency directly. `metis optimise` then
searches for instructions that raise right answers, cut wrong ones, and make the agent escalate rather
than guess, and proves the result on held-out cases it did not train on.

From the Metis paper (December 2026): on TeleLogs with Claude Haiku 5.5, 360 held-out cases, the
plain instruction gave 199 right, 80 wrong and 81 escalated. The Metis instruction gave 287 right, 27
wrong and 46 escalated: wrong answers fell by two thirds in that run, and the agent still answered most
cases. Two more optimisation runs made 54 and 43 wrong answers.

## What Metis does not promise

- Not word-for-word identical output. The wording will differ; the decision should not.
- Not zero wrong answers. It lowers them and tells you how many remain.
- Not a result on cases unlike your labelled ones. The card says "self-reported": it is measured by you,
  on your cases, and not audited.

If you need an answer to be identical every time, put the decision in code and let the model feed it:
extract the fields with the model, decide with a function. Metis is for the part that has to stay a
judgement call.
