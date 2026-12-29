# ThinkerWave

[English](README.md) | 日本語

> 日本語が母語の人が調整した AI による翻訳です。英語版と内容が違うときは、[英語版](README.md)を優先してください。

[![PyPI](https://img.shields.io/pypi/v/thinkerwave)](https://pypi.org/project/thinkerwave/)
[![Python](https://img.shields.io/badge/python-3.10%2B-blue)](https://pypi.org/project/thinkerwave/)
[![License](https://img.shields.io/badge/license-Apache--2.0-blue)](LICENSE)
[![MCP server](https://img.shields.io/badge/MCP-server-black)](docs/mcp.md)
[![CI](https://github.com/thinkerwave-ai/thinkerwave/actions/workflows/ci.yml/badge.svg)](https://github.com/thinkerwave-ai/thinkerwave/actions/workflows/ci.yml)
[![thinkerwave-ai/thinkerwave MCP server](https://glama.ai/mcp/servers/thinkerwave-ai/thinkerwave/badges/score.svg)](https://glama.ai/mcp/servers/thinkerwave-ai/thinkerwave)

正解が1つに決まらない問題に取り組む、自律型のリサーチエージェントです。たとえば、信用リスクのストレステスト、価格設定と解約率、市場への参入、デューデリジェンス、創薬プログラムの選定のような問題です。

渡すのは、解きたい問題と、確かだと分かっている事実です。ThinkerWave は調査と計算をし、出した結果を自分で点検して、もう一度取り組みます。ラウンドを重ねながら、いちばん良い答えを残していきます。

受け取れるのは、答えとその確信度、そして主張ごとの根拠です。根拠には **verified**（確認済み）、**assumption**（仮定）、**guess**（推測）のどれかが付きます。グラフや表が作られたときは、それも一緒に届きます。

![ターミナルで ThinkerWave を実際に2ラウンド動かしたところ](docs/assets/demo.gif)

```bash
pip install thinkerwave
export THINKERWAVE_API_KEY=tw_live_…      # create one at thinkerwave.ai/app → Settings → API keys
tw run "Should we raise prices 15%, 8%, or hold? 1,200 customers at \$85/month, 3.1% monthly churn." \
  --given "last 8% increase spiked churn to 4.6% for three months" --rounds 6 --watch
```

**Claude Code や Cursor から使う：** コーディングアシスタントが、難しい問いを ThinkerWave に任せて、根拠まで読み取れるようになります。`pip install "thinkerwave[mcp]"` のあとに、`claude mcp add thinkerwave -- thinkerwave-mcp` を実行してください。

**Python から使う：** `examples/` に例があります。

**このリポジトリにあるもの：** Python SDK、`tw` コマンド、MCP サーバー、API リファレンス、答えと根拠の形式です。ThinkerWave の本体は、ThinkerWave のクラウドで動きます。ここにあるのは本体への入り口で、エンジンは入っていません。

どのアカウントにも、無料で実行できる分が付いています。上限は `docs/limits.md` にあります。ThinkerWave の答えが間違っていたら、run id を添えて issue を立ててください。
