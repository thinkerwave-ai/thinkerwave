# Pricing

**Measuring is free forever. Improving is paid.**

`metis check`, `metis compare` (including the CI gate), `metis cases`, the labelling page, the MCP server
and the runtime helper run on your machine, need no account and have no limits. Your own model calls are
billed by your own provider.

| | Free | Pro | Team | Enterprise |
|---|---|---|---|---|
| Price | $0 | $49 a month, 1 seat | $399 a month per organisation, 10 seats | from $2,000 a month, annual |
| check, compare, CI gate, case builder, MCP, runtime helper | unlimited, local | yes | yes | yes |
| `metis optimise` | your first run is included; after that $25 per run | 5 runs a month, $12 per extra run | 30 runs a month, $10 per extra run | volume contract |
| Cards | public, labelled "self-reported" | private cards; agree-or-escalate across three instructions; resumable runs | shared run history, team registry, data processing agreement, zero-retention option (no 30-day abuse log; only the billing record is kept), invoicing | SSO and SCIM, audit logs, data residency, rewriter in your own cloud, SLA, paid pilot |

An optimise run is the unit we bill: one session of rewrite generations plus the held-out proof, up to
the budget you set. We never bill by token or by case. Rewrites run on ThinkerWave's side and are included
in the run price. The model calls Metis makes to test your agent go to your provider on your key, so
set `--max-spend` and read the estimate that `metis optimise` prints before it starts.

Prices are in US dollars, exclude tax, and are listed on https://thinkerwave.ai/pricing, which is the
authority if it differs from this page.
