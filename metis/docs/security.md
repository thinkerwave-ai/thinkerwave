# Security and privacy

Metis reads your cases, runs your code if you point it at some, and can send evidence to a rewriter. This
page says exactly what it will and will not do.

## Files Metis reads from a project

Everything Metis reads from a project lives directly in `metis/`: `agent.yaml`, the instruction file, the
case file and ensemble members. `instruction_file` in `agent.yaml` must be a plain file name such as
`instruction.md` (no folders, no `..`, not an absolute path), and `--cases` names a file in `metis/` the same
way. After following symbolic links, the file must still be directly inside `metis/`; a link pointing
anywhere else is refused before anything is read. So a cloned repository cannot make Metis read, and send
to a model provider, a file such as `/etc/hosts` or `~/.ssh/config`.

## Code that runs, and remote endpoints: the trust gate

A project can name your own Python code: a function for `agent:` in endpoint mode, or `python:` for the
scorer. It can also name a remote HTTP endpoint for `agent:`, which receives your cases and instruction. A
repository you have just cloned can name anything. So Metis runs project code, and calls an endpoint that is
not on this machine (anything but `localhost`, `127.0.0.1` and `::1`), only after you approve it:

```bash
metis trust
```

- `metis trust` shows the endpoint URL (if any) and the files it approves.
- The approval is a hash of `agent.yaml` (which holds the endpoint URL), the module files it names, and
  those modules' parent packages (their `__init__.py` runs on import). Change any of them, including the
  URL, and the approval is withdrawn.
- **The scope is exactly those files. It does not cover modules they import.** If your agent imports
  `helpers.py`, review `helpers.py` yourself: editing it does not invalidate the approval.
- Approvals live in `~/.config/thinkerwave/metis.toml` (mode 600), never in the project, so a cloned
  repository cannot arrive pre-approved.
- In CI, where nobody can approve, pass `--trust` explicitly.
- **In production, the accepted `agent.lock` is the approval.** `metis accept` records the same fingerprint
  in `agent.lock`. `Agent.load(...).ask()` checks it and, when it matches, runs the project's Python agent or
  calls its remote endpoint without a per-machine `metis trust` record, so deploy hosts and containers need
  none. Edit a referenced module, a parent package's `__init__.py`, `agent.yaml` or the endpoint URL after
  accepting and `Agent.load` raises `LockMismatch` until you review the change and run `metis accept` again.
  A lock written by an older Metis, without the fingerprint, is refused the same way. Without an
  `agent.lock`, `Agent` still needs a trust record. The CLI and the MCP server are unchanged: they always
  need `metis trust` or `--trust`, whatever `agent.lock` says. Review a project before running `metis accept`
  on it, because an `agent.lock` that arrives with a repository approves whatever code that repository holds.

## Endpoint requests (SSRF rules)

When `agent:` is an HTTP address, Metis will only talk to it under these rules:

- `http://` is allowed only for `localhost`, `127.0.0.1` and `::1`. Anything else must be `https://`.
- A remote host is resolved first and every address it returns must be public. Private, loopback,
  link-local, multicast, reserved and unspecified addresses are refused, including an IPv4 address written
  inside IPv6. The connection then goes to the address that was checked, so a second DNS lookup cannot
  point somewhere else.
- Redirects are not followed.
- Compressed responses are refused, responses over 1 MB are refused, and a request ends after 60 seconds.
- Your proxy environment variables are ignored for these calls.

## The labelling page

`metis cases label` serves a page for turning logs into cases. Log text is untrusted, so:

- It listens on `127.0.0.1` only.
- Every request needs a random per-session token. Requests with an unexpected `Host` (DNS rebinding) or
  `Origin` are refused.
- Case text is never put into HTML. It is sent as data and written with `textContent`, under a strict
  Content-Security-Policy.
- A draft answer from `--draft-with` is shown as "suggested, unconfirmed" and is saved only if you confirm
  it. No model decides what is correct.

## What `metis optimise` sends

Nothing else in Metis talks to ThinkerWave. Before its first call, and once per project, `metis optimise`
prints what it will send, and the host it will send it to, and asks. In summary:

- When a session opens: the `task` line and the model name from `agent.yaml`.
- Each generation: the current instruction; the training counts and score; up to 7 failed cases with their
  input (each cut to 2,600 characters), the expected answer, the answers given and one line of reasoning;
  the ids of cases whose answers differ between runs; average tokens per case; whether `--cheap` and
  `--redact` are set.
- With `--redact`, no case inputs are sent. The given answers and reasoning lines are still sent and may
  quote the input. This is weaker: the rewriter works best when it can see the failed inputs.

Your model calls go to your own provider with your own key. ThinkerWave never sees that key.

**Consent scopes.** Consent is stored per project in your user config, in one of two scopes: `inputs`
(case inputs included) or `redacted` (none). Agreeing to `redacted` does not cover a later run that sends
inputs: Metis asks again. A cloned repository cannot carry consent with it.

**Your instruction is never overwritten automatically.** `metis optimise` writes a proposal.
`metis accept` shows a diff and writes `instruction.md` only after you say yes, keeping the old file.
Case text can be written by customers, so read the diff before accepting: look for rules that mention
specific ids, codes or addresses, or that tell the agent to take actions.

## The MCP server (`metis-mcp`)

`metis-mcp` lets an AI assistant drive Metis from your editor. It is built to be safe when the assistant
is the one holding the controls:

- Every path a tool is given is confined to the project folder (symbolic links are resolved first), so it
  cannot reach `~/.ssh` or anything else outside the project. The files a tool reads because `agent.yaml`
  names them (the instruction and the cases) follow the stricter rule above: a plain file directly inside
  `metis/`.
- Inside the project, it refuses secret-like files: any path with a component named `.env` or `.env.*`,
  `.ssh`, `.git`, `.netrc`, `.npmrc`, `.pypirc` or `.git-credentials`, a file ending in `.pem`, `.key`,
  `.p12` or `.pfx`, or a file whose name starts with `id_rsa`, `id_ed25519` or `credentials`. The same rule
  applies to the instruction and case files that `agent.yaml` names. The error is "refused: looks like a
  secret file". This is a filename rule, not a scan of file contents: **keep secrets out of the project
  folder.**
- It has no tool to publish, to `accept` an instruction, to log in, or to approve trust or consent. Those
  steps stay with you in a terminal.
- Every tool that spends money on your model key (`check`, `compare`, `optimise`) is off until you set a
  spend cap yourself in your user config (`mcp_spend_cap_usd`, default 0). It runs only for models whose
  cost Metis can measure (a known price; not your own endpoint), and the cap covers the whole tool call:
  the main and `vs` runs of a check, or A and B of a compare, share one budget. A reply that reports no
  token usage stops the call. Up to 10 calls already in flight can finish past the cap.
- A paid `optimise` also needs a recent cost estimate that you have seen and confirmed, and consent you
  gave in a terminal.
- Output is scrubbed of your API keys before it is returned.

## Data retention

ThinkerWave keeps the billing record and 30-day abuse logs. The logs hold no case content. Case inputs,
expected answers and instructions sent to the rewriter are not stored beyond the request.

## Secrets and files

- Keys are read from environment variables or your user config (mode 600). They are never written into the
  project and never printed.
- `metis init` adds `metis/runs/` and `metis/cases*.jsonl` to `.gitignore`. The case importer warns about
  personal data and `--redact-field` replaces chosen fields with `[redacted]`.
- Cards say "self-reported": measured by you, on your cases, and not audited.

## Reporting a problem

Email security@thinkerwave.ai. Please do not open a public issue for a vulnerability.
