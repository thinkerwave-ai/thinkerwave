# Quickstart

About ten minutes, and a few dollars of your own model calls. Nothing here needs a ThinkerWave account.

## 1. Install

```bash
pip install thinkerwave-metis
metis --version
```

`npx thinkerwave-metis --version` runs the same program through `uvx` (uv fetches Python for you if needed) or `pipx` (which needs Python already installed).

## 2. Make a project

Run this in the folder that holds your agent:

```bash
metis init
```

It creates `metis/agent.yaml`, an empty `metis/instruction.md` and an empty `metis/cases.jsonl`, and adds
`metis/runs/` and `metis/cases*.jsonl` to your `.gitignore` so your cases stay out of git.

Edit `metis/agent.yaml`. The two lines that matter:

```yaml
task: Classify each support ticket as low, normal or high priority.
model: anthropic/claude-haiku-5-5
```

`task` says what the agent decides and what a correct answer looks like. `model` is `provider/model`:
`anthropic/`, `openai/`, `azure/`, `bedrock/` or `openai-compatible/<model>`. Keys come from
environment variables (`ANTHROPIC_API_KEY`, `OPENAI_API_KEY`, and so on), never from the file. For
`openai-compatible/`, the server's base URL also comes only from the environment
(`OPENAI_COMPATIBLE_BASE_URL`, key in `OPENAI_COMPATIBLE_API_KEY`): a model string containing a URL is
rejected, so a cloned `agent.yaml` cannot send your key to a server of its choosing.

Optional: `allowed_answers: [low, normal, high]` lists the answers you expect. Answers outside the list are
still scored by the scorer, and the card counts them ("answers outside allowed_answers: N", with up to five
case ids) so you can spot a model inventing labels. The escalate token never counts as outside.

Write the rules your agent should follow in `metis/instruction.md`. A plain two-line instruction is a
fine start; that is the baseline Metis will beat.

## 3. Get labelled cases

A case is an input and the answer a person agreed was right:

```json
{"id": "t-001", "input": "Customer cannot log in after a password reset.", "expected": "high"}
```

Aim for at least 70 cases, ideally 100 or more. Fewer than that and a proof will be weak.

No answer key? Build one from your logs:

```bash
metis cases import logs.jsonl --format jsonl --input-field input --answer-field output --sample 100
metis cases label
```

`import` turns a log into draft cases (formats: jsonl, csv, langsmith, langfuse, openai, dspy, promptfoo;
`--redact-field` hides personal data). `label` opens a page on `127.0.0.1` that shows one case at a time:
you confirm, correct or skip. Only your decisions are saved. If you have a labelled file already,
`metis init --from-dataset cases.csv --format csv` (columns `input` and `expected`) builds the project and
the cases in one step.

## 4. Measure

```bash
export ANTHROPIC_API_KEY=...
metis check --max-spend 5
```

Each case runs three times. The card reports right, wrong and escalated counts, net (right minus wrong),
precision, how often the agent gave the same answer on every run, cost per 1,000 cases (or "not
measured" if the provider reports no usage), and replies that could not be parsed. An answer of
`ESCALATE` counts as neither right nor wrong. It is saved in `metis/runs/` as markdown, JSON and HTML.

Add `--vs anthropic/claude-opus-5-5` to run a stronger model on the same cases for comparison.

Check is free forever and never leaves your machine, except for the calls to your own model provider.

## 5. Improve

```bash
metis login           # paste your Metis API key; needed only for optimise
metis optimise --max-spend 10
```

Optimise splits your cases into training and held-out sets, rewrites the instruction over a few
generations, then runs the old and new instruction on the held-out cases three times each. Before the
first call it prints exactly what will be sent to ThinkerWave and asks once per project. It never changes
your instruction by itself:

```bash
metis accept
```

shows the card's proof lines and a diff and, if you say yes, writes `instruction.md` (the old one is kept)
and `agent.lock`. It refuses if `agent.yaml` (model, mode, format or agent) changed since the optimise run,
because the proof was measured on that setup. If the proof shows the proposal is worse, only typing `yes` in
full accepts it.
The card says whether the improvement is proven: a paired bootstrap on net score whose 95% interval
excludes zero, and an exact McNemar test for fewer wrong answers.

## 6. Keep it from regressing

```bash
metis compare --a-model anthropic/claude-haiku-5-5 --b-model anthropic/claude-sonnet-5-5 --ci
```

Exit code 1 only if wrong answers rise and the rise is significant (McNemar p below 0.05). Use it in CI
when you change a model, an instruction or a prompt template. `--junit report.xml` writes JUnit XML.

`metis init` keeps `metis/cases*.jsonl` out of git, because case files often hold customer text. For CI,
commit a separate case file you are happy to share, for example `metis/ci_cases.jsonl` (that name is not
ignored), and point the run at it:

```bash
metis compare --a-model anthropic/claude-haiku-5-5 --b-model anthropic/claude-sonnet-5-5 --ci \
  --cases ci_cases.jsonl --trust
```

`--cases` names a file in `metis/`. Pass `--trust` only if the project runs your own Python code or calls a
remote endpoint and you have reviewed it. If a run stops early (a spend or call limit, or failed calls),
Metis prints the exact `--resume` command that finishes it without redoing the cases already done.

## 7. Your agent has code around it?

If the agent is a LangChain graph, an OpenAI Agents SDK app or a web service, use endpoint mode, so Metis
tests what you actually run: [endpoint-mode.md](endpoint-mode.md). If it runs your own Python, Metis asks
you to approve it once:

```bash
metis trust
```

## Exit codes

| Code | Meaning |
|---|---|
| 0 | done |
| 1 | `compare --ci` only: wrong answers rose significantly (the CI gate) |
| 2 | usage error, declined, or unavailable: a bad file, a missing key, an unapproved project, you said no, every run failed, the service is unavailable, or the evidence `metis accept` needs is missing |
| 3 | stopped at your `--max-spend` or `--max-calls`; the card is marked incomplete (resumable) |
| 4 | internal error: a bug in Metis; please report it with the command you ran |

## Next

- [Endpoint mode](endpoint-mode.md)
- [Security and privacy](security.md)
- [Pricing](pricing.md)
- [Examples](../examples)
