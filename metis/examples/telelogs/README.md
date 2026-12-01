# Example: TeleLogs (5G root-cause analysis)

**The task.** Each case is a 5G network troubleshooting question: drive-test data showing a drop in
downlink throughput, and a list of numbered root causes. The agent picks the one that explains the data.
This is a task where one wrong call costs a field visit, so "escalate to an engineer" is a good answer
when the data is ambiguous.

**The data.** [TeleLogs](https://huggingface.co/datasets/netop/TeleLogs) by the NetOp team at Huawei Paris
Research Center, MIT licence ([paper](https://arxiv.org/abs/2507.21974)). It is gated: request access on
the dataset page, and respect its owners' request not to re-share it. This repository ships no rows.

**Fetch it.**

```bash
export HF_TOKEN=...        # a read token for the account that was granted access
python fetch.py            # writes metis/cases.jsonl in this folder
```

If the download fails, the script prints what to do by hand (`python fetch.py --file path/to/test.json`).
The script finds the question and answer fields by name; if the dataset's fields differ, it lists them
and stops rather than guessing.

**Run it.**

```bash
export ANTHROPIC_API_KEY=...
metis check --project .
```

**What the paper reports** (from the Metis paper (draft, 1 Dec 2026); Claude Haiku 5.5, 360 held-out
cases, in `expected.json`):

| | right | wrong | escalated | net | precision | $ per 1k cases |
|---|---|---|---|---|---|---|
| Haiku 5.5, plain instruction | 197 | 80 | 83 | 117 | 0.711 | 1.49 |
| Haiku 5.5, Metis instruction | 286 | 27 | 47 | 259 | 0.914 | 1.98 |
| Opus 5.5, plain instruction | 309 | 51 | n/a | 258 | 0.858 | 26.09 |
| Fable 5.2, plain instruction | 331 | 12 | n/a | 319 | 0.965 | 86.55 |

Net is right minus wrong. Precision is right divided by right plus wrong. These are figures from the
paper's own held-out split; a different sample of cases will give different numbers. Metis cards from your
own runs are self-reported.
