# Example: ContractNLI (is this clause in the NDA?)

**The task.** Each case is a hypothesis about a non-disclosure agreement ("Some obligations of the
agreement may survive termination") and the agreement's full text. The agent answers `Entailment`,
`Contradiction` or `NotMentioned`. A confident wrong answer here is a missed clause, so "escalate to a
lawyer" is a good answer when the text is unclear.

**The data.** [ContractNLI](https://stanfordnlp.github.io/contract-nli/) by Koreeda and Manning (2021),
released under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). This repository ships no rows;
`fetch.py` downloads the dataset from the authors' site.

**Fetch it.**

```bash
python fetch.py                       # test split, 360 cases (seed 0), writes metis/cases.jsonl
python fetch.py --n 100 --split dev   # a smaller set from the dev split
python fetch.py --file test.json      # if you downloaded and unzipped it yourself
```

Each contract and hypothesis pair becomes one case. Contracts are long: set `max_tokens` and your
budget accordingly, and run `metis check --max-spend 5` first.

**Run it.** Edit the `model:` line in `metis/agent.yaml` to a model you can call (the file shows the
`openai-compatible/<model>` form: set `OPENAI_COMPATIBLE_BASE_URL` to your provider's base URL and
`OPENAI_COMPATIBLE_API_KEY` to its key), then:

```bash
metis check --project .
```

**What the paper reports** (from the Metis paper (December 2026), run 1 of 3; Qwen3-235B, 360 held-out cases,
in `expected.json`):

| | right | wrong | net | precision | $ per 1k cases |
|---|---|---|---|---|---|
| Qwen3-235B, plain instruction | 268 | 92 | 176 | 0.744 | 1.21 |
| Qwen3-235B, Metis instruction | 301 | 59 | 242 | 0.836 | 1.58 |
| Opus 5.5, plain instruction | 291 | 68 | 223 | 0.811 | 35.59 |
| Fable 5.2, plain instruction | 304 | 56 | 248 | 0.844 | 72.51 |

Runs 2 and 3 of the optimiser scored 218 and 217 net with 71 wrong each. Net is right minus wrong. Precision is right divided by right plus wrong. A different sample of cases
will give different numbers. Metis cards from your own runs are self-reported.
