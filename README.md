<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/sambanova-logo-dark.png">
    <img src="assets/sambanova-logo.png" alt="SambaNova" width="320">
  </picture>
</p>

<h1 align="center">SambaNova sample agent dataset</h1>

<p align="center">
  1,000 recorded coding-agent sessions for benchmarking agentic inference with AIPerf / InferenceX AgentX.
</p>

---

The dataset is built from real recorded coding-agent sessions on real GitHub issues. 90% of
sessions reach 8K to 64K tokens of context and the rest go up to 256K. Replies have a median of
about 540 tokens, and sessions pause between requests (median about 5 seconds), matching the
reply-length and pacing profile of the InferenceX AgentX corpus.

It is the sample dataset used in SambaNova's customer benchmarking guide for Kimi K3.1 on SN50,
and the reference results in that guide were measured with it.

## Download

Get the zip from the [v4 release](../../releases/tag/v4) (42.5 MB), check it and unpack it:

```bash
curl -LO https://github.com/snova-kwasia/agent-x-dataset/releases/download/v4/agent-x-dataset-v4-20261224T075002Z.zip
shasum -a 256 -c SHA256SUMS.txt        # Linux: sha256sum -c SHA256SUMS.txt
unzip agent-x-dataset-v4-20261224T075002Z.zip
cd agent-x-dataset
```

Run every command below from inside the unpacked `agent-x-dataset` folder. `START-HERE.md` in the
zip has the full file list.

## What is in the zip

| Path | What it is |
|---|---|
| `agentx/real-full-1000/` | The 1,000 sessions as AgentX traces, for AIPerf |
| `agentx/real-pilot-50/` | 50-session subset with the same mix, for smoke tests |
| `data/real-full-1000.jsonl` | The same sessions with full messages, tool schemas and tool results |
| `scripts/` | `replay.py`, `report.py`, `validate.py`, `to_aiperf.py` and the build scripts |
| `manifests/` | Per-row sources and a reference test report |
| `ATTRIBUTION.md` | Sources and licences |

## Run it

Install the client (Python 3.11 to 3.13):

```bash
python3 -m venv .venv-aiperf && . .venv-aiperf/bin/activate
pip install 'agentx-harness==1.0.15'
```

Set the endpoint details, then run once per concurrency level:

```bash
export URL="https://<endpoint-host>"      # without /v1: the client adds it
export OPENAI_API_KEY="<api-key>"
export MODEL="<served-model-name>"
export TOKENIZER="<hugging-face-tokenizer-id>"
export AIPERF_HTTP_X_DYNAMO_SESSION_ID_FROM_CORRELATION_ID=true
export AIPERF_DATASET_MMAP_CACHE_ENABLED=false

CONC=128
agentx profile --scenario agentx --unsafe-override \
  --url "$URL" --api-key "$OPENAI_API_KEY" \
  --model "$MODEL" --tokenizer "$TOKENIZER" --tokenizer-trust-remote-code \
  --custom-dataset-type weka_trace --input-file agentx/real-full-1000 \
  --num-dataset-entries 1000 \
  --concurrency "$CONC" --benchmark-duration 1200 \
  --extra-inputs '{"ignore_eos": true, "temperature": 1.0, "top_p": 0.95}' \
  --output-artifact-dir "results/agentx_conc_${CONC}"
```

For a quick smoke test first, use `--input-file agentx/real-pilot-50 --num-dataset-entries 50
--concurrency 2`.

Notes:
- `--concurrency` is the number of open sessions. Sessions pause between requests, so far fewer
  requests run at once.
- `--unsafe-override` is needed because AgentX only scores its own corpus as an official
  submission. Results are marked `submission_valid=false`, which is expected.
- `AIPERF_DATASET_MMAP_CACHE_ENABLED=false` avoids a warmup error in agentx-harness 1.0.15
  (`'Worker' object has no attribute '_conversation_cache'`).

## Bring your own sessions

If your agent logs hold one session per line as `{"messages": [...], "tools": [...]}`, convert
them to AIPerf's `mooncake_trace` format with [`to_aiperf.py`](to_aiperf.py) (Python 3.9 or newer,
standard library only):

```bash
python3 to_aiperf.py my_agent_logs.jsonl --out my_sessions.mooncake.jsonl
```

It checks every session first and skips, with the reason, any session whose tool calls and tool
results do not match. Then run AIPerf with `--custom-dataset-type mooncake_trace --input-file
my_sessions.mooncake.jsonl`. `python3 to_aiperf.py --help` lists the options.

## Data handling

Send only data that is safe to expose when the endpoint is reached without encryption. This
dataset contains only public data: GitHub issues, open-source code and agent trajectories
published on Hugging Face.

## Licence

- **Data** (the sessions in the zip: `data/` and `agentx/`): CC BY 4.0, the licence of its
  sources (Nebius SWE-rebench and NVIDIA SWE-Hero OpenHands trajectories). See
  [LICENSE-DATA](LICENSE-DATA). Credit the sources when you share the data; sources and
  citations are in [ATTRIBUTION.md](ATTRIBUTION.md).
- **Scripts only** (`to_aiperf.py` and the scripts in the zip): Apache License 2.0. See
  [LICENSE](LICENSE). The Apache licence does not cover the data.
- The SambaNova name and logo are trademarks of SambaNova Systems, Inc. and are not covered by
  either licence.

## Versions

| Version | Date | Notes |
|---|---|---|
| v4 | 24 Dec 2026 | Reply lengths and pauses matched to the AgentX corpus |
