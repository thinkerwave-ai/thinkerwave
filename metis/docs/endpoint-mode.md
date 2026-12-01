# Endpoint mode: test the agent you actually run

Most agents are more than a prompt: a LangChain graph, an OpenAI Agents SDK app, a retrieval pipeline,
tool calls, or a service written in another language. In endpoint mode Metis calls your agent for each
case and reads only the answer.

```yaml
# metis/agent.yaml
task: Route each support email to billing, technical or sales.
mode: endpoint
agent: myapp.agent:answer          # a Python function, or an http(s) URL
instruction_file: instruction.md
scorer: exact
```

## The one thing your agent must do

**Use the `instruction` it is given.** Metis passes your current instruction, with a short answer-format
note on the end, as the first argument. Your agent must use that text as its system prompt (or as the part
of its prompt that Metis improves). If it ignores the argument, every instruction scores the same and
`metis optimise` has nothing to improve.

Keep the end of the instruction intact: it asks for a final line of JSON, `{"answer": "...", "reasoning":
"..."}`, and `"ESCALATE"` when the rules do not single out one answer. That is how Metis reads the reply.

## A Python function

The function takes `(instruction: str, case_input)` and returns a string or a dict
(`{"answer": ..., "reasoning": ..., "usage": {"input_tokens": ..., "output_tokens": ..., "model": ...}}`).
It may be `async`. If it returns `usage`, the card reports cost; if not, the card says "not measured".

Because it is your code, Metis asks you to approve it once (`metis trust`) and again whenever
`agent.yaml` or the module changes. In CI, pass `--trust`.

**A call has 60 seconds.** After that Metis records the case as failed ("error", left out of the figures)
and moves on. A plain (non-`async`) function runs in a worker thread, and Python cannot stop a thread: a
call that hangs keeps running in the background until it returns or the `metis` process exits. Give your
own HTTP clients and model calls a timeout shorter than 60 seconds so a stuck call cannot pile up.

**Import everything at the top of the module.** While Metis loads your function it temporarily puts your
project folder on the import path, then removes it. An import inside the function body (`import helpers`
or `from myapp import tools` run lazily) will fail with `ModuleNotFoundError`, because the project path is
gone by then. Top-level imports, installed packages and the standard library all work.

### LangChain

```python
# myapp/agent.py
from langchain_anthropic import ChatAnthropic
from langchain_core.messages import HumanMessage, SystemMessage

llm = ChatAnthropic(model="claude-haiku-5-5", temperature=0)


def answer(instruction: str, case_input):
    reply = llm.invoke([SystemMessage(content=instruction), HumanMessage(content=str(case_input))])
    return reply.content
```

For a LangGraph agent, pass `instruction` as the system message of the graph's state (or as the
`prompt` of `create_react_agent`) and return the last message's text.

### OpenAI Agents SDK

```python
# myapp/agent.py
from agents import Agent, Runner


def answer(instruction: str, case_input):
    agent = Agent(name="router", instructions=instruction, model="gpt-5")
    result = Runner.run_sync(agent, str(case_input))
    return result.final_output
```

## An HTTP endpoint

```yaml
agent: http://localhost:8000/answer
```

Metis sends `POST` with `{"instruction": "...", "input": "...", "case_id": "..."}` and expects JSON back:
`{"answer": "...", "reasoning": "...", "usage": {...}}`. Only `answer` is required.

Limits, for your safety: plain `http://` is allowed only for `localhost`, `127.0.0.1` and `::1`; any other
host must use `https://` and resolve to a public address; redirects are not followed; a request times out
after 60 seconds; a response over 1 MB is refused. An endpoint on this machine needs no `metis trust`. A
remote endpoint receives your cases and instruction, so it needs approval: `metis trust` shows the URL and
approves it; changing the URL withdraws the approval. In CI, pass `--trust`.

### FastAPI

```python
# server.py
from fastapi import FastAPI
from pydantic import BaseModel

app = FastAPI()


class Ask(BaseModel):
    instruction: str
    input: str
    case_id: str | None = None


@app.post("/answer")
def answer(body: Ask):
    text = run_my_agent(rules=body.instruction, user_input=body.input)  # your code
    return {"answer": text}
```

### Express

```javascript
// server.js
import express from "express";

const app = express();
app.use(express.json());

app.post("/answer", async (req, res) => {
  const { instruction, input } = req.body;
  const text = await runMyAgent({ systemPrompt: instruction, userInput: input }); // your code
  res.json({ answer: text });
});

app.listen(8000, "127.0.0.1");
```

Bind to `127.0.0.1` while you test, so only your machine can reach the endpoint.

## Then it is the same as prompt mode

```bash
metis check
metis optimise
metis accept
```

After `metis accept`, load the accepted instruction in production with the runtime helper
(`from metis import Agent; Agent.load("metis/agent.yaml").ask(text)`), or read `metis/instruction.md`
yourself. The helper refuses to run an instruction, ensemble member or setting (model, mode, format, agent,
max_tokens, escalate_token, scorer) that `agent.lock` has not accepted. A project with no `agent.lock` (you
never optimised) still runs, with a one-time warning that the instruction is unaccepted.

**The accepted `agent.lock` is the production approval.** For a Python agent or a remote endpoint, `metis
accept` also records a fingerprint of `agent.yaml` (including the URL), the agent module and its parent
packages. `Agent.load(...).ask()` verifies it and then calls the agent without a `metis trust` record, so a
deploy host or container needs none. If the module or URL changes after you accept, `Agent.load` raises
`LockMismatch`; review the change and run `metis accept` again. Without an `agent.lock`, `Agent` still
requires `metis trust`. The CLI (`check`, `compare`, `optimise`) and MCP always require `metis trust` or
`--trust`.
