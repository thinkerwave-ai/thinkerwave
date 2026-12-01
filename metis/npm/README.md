# thinkerwave-metis (npx wrapper)

Runs [Metis by ThinkerWave](https://github.com/thinkerwave-ai/thinkerwave/tree/main/metis), the Python
command line that measures and improves a cheap model's agent on your labelled cases, without a Python install step:

```bash
npx thinkerwave-metis init
npx thinkerwave-metis check
```

This package contains no code beyond a launcher and has no install scripts. It runs

```
uvx --from thinkerwave-metis==0.1.0 metis <your arguments>
```

and, if `uvx` is not installed, `pipx run --spec thinkerwave-metis==0.1.0 metis <your arguments>`. The
Python package version is pinned to the exact version of this npm package. You need
[uv](https://docs.astral.sh/uv/) (it fetches Python itself) or [pipx](https://pipx.pypa.io/) (which needs Python) on your PATH.

Arguments, standard input and output, and the exit code pass straight through. SIGINT and SIGTERM sent to
the launcher are forwarded to Metis.

TODO for release: pin the Python package by hash as well as by version once the PyPI release's hashes are
published.
