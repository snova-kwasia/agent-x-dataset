#!/usr/bin/env python3
"""Convert OpenAI-format agent trajectories to an AIPerf custom dataset.

Input: JSONL, one trajectory per line, with at least
    {"messages": [OpenAI chat messages: system/user/assistant(tool_calls)/tool], "tools": [...]}
"id" and "tools" are optional. This is the shape most agent frameworks log
(OpenHands, SWE-agent, LangChain/LangGraph traces, raw API request logs).

Two output formats (--format):

  mooncake  (default; use for tool-calling agents)
      --custom-dataset-type mooncake_trace
      One row per model call. Each row carries the recorded history up to that
      call ("messages"), the tool definitions ("tools") and the recorded reply
      length ("output_length"). Rows sharing a session_id are sent in order, one
      at a time per session, so the prefix cache sees the same growing context a
      real agent produces. Real tool_calls and tool messages go to the server
      exactly as recorded (teacher-forced replay).
      File size grows with turns x context; use --max-turns to bound it.

  multi_turn  (use for chat sessions without tool calls)
      --custom-dataset-type multi_turn
      One row per session: {"session_id", "turns": [{"text", "output_length"}]}.
      AIPerf adds the model's live replies to the history. Tool calls cannot be
      expressed here: tool results are flattened to user text and the tool
      definitions are attached with "extra", so the conversation drifts from the
      recording as soon as the live model calls a different tool.

Usage (Python 3.9+, standard library; tiktoken optional for exact counts):
  python3 to_aiperf.py my_agent_logs.jsonl --out my_sessions.mooncake.jsonl
  python3 to_aiperf.py my_chat_logs.jsonl --format multi_turn --out my_sessions.jsonl

Options:
  --max-turns K      keep the last K model calls of each session (default 32, 0 = all).
                     The first kept call still carries the full recorded history.
  --output-length N  send the same output_length (a max_tokens cap) on every row.
  --min-output / --max-output
                     otherwise output_length is the recorded reply length, clamped to
                     this range (default 4096 / 16384). output_length is a cap: the
                     model stops where it would anyway. Recorded replies from another
                     model are often shorter than a reasoning model's reply, so the
                     floor stops replies being cut before the tool call.
  --limit N          convert only the first N sessions (for a quick test file).
  --strict           stop on the first malformed session instead of skipping it.

The input is checked first: every session needs a messages list; every assistant
tool call needs a matching tool message (tool_call_id) and every tool message a
matching call. Sessions that fail are skipped and listed.
"""
import argparse, json, statistics, sys

try:
    import tiktoken
    _enc = tiktoken.get_encoding("cl100k_base")
    def ntok(s): return len(_enc.encode(s or "", disallowed_special=()))
except ImportError:  # rough fallback: 4 characters per token
    def ntok(s): return max(1, len(s or "") // 4)


def reply_tokens(m):
    """Length of a recorded assistant reply: text plus tool-call JSON."""
    n = ntok(m.get("content") if isinstance(m.get("content"), str) else json.dumps(m.get("content") or ""))
    for tc in m.get("tool_calls") or []:
        n += ntok(json.dumps(tc.get("function", tc), ensure_ascii=False))
    return n


def text_of(m):
    c = m.get("content")
    if isinstance(c, list):  # content parts
        c = "\n".join(p.get("text", "") for p in c if isinstance(p, dict))
    return c or ""


def check(traj):
    """Return a list of problems with one session (empty if it is fine)."""
    msgs = traj.get("messages")
    if not isinstance(msgs, list) or not msgs:
        return ["no 'messages' list"]
    probs, open_calls = [], set()
    roles = [m.get("role") for m in msgs if isinstance(m, dict)]
    if len(roles) != len(msgs):
        return ["a message is not a JSON object"]
    bad = sorted({r for r in roles if r not in ("system", "user", "assistant", "tool", "developer")}, key=str)
    if bad:
        probs.append(f"unknown roles {bad}")
    if roles.count("system") > 1:
        probs.append(f"{roles.count('system')} system messages")
    if "assistant" not in roles:
        probs.append("no assistant messages, so no model calls to replay")
    for m in msgs:
        if m.get("role") == "assistant":
            for tc in m.get("tool_calls") or []:
                open_calls.add(tc.get("id"))
        elif m.get("role") == "tool":
            cid = m.get("tool_call_id")
            if cid not in open_calls:
                probs.append(f"tool message {cid!r} has no matching tool call")
            open_calls.discard(cid)
    if open_calls - {None}:
        # an unanswered call is fine only on the very last assistant message
        last = msgs[-1]
        last_ids = {tc.get("id") for tc in last.get("tool_calls") or []} if last.get("role") == "assistant" else set()
        if open_calls - last_ids - {None}:
            probs.append(f"{len(open_calls - last_ids - {None})} tool call(s) never answered")
    if traj.get("tools") is not None and not isinstance(traj.get("tools"), list):
        probs.append("'tools' is not a list")
    return probs


def out_len(a, n):
    return a.output_length if a.output_length else max(a.min_output, min(a.max_output, n))


def to_mooncake(i, traj, a, mean_out):
    msgs, tools = traj["messages"], traj.get("tools") or None
    sid = str(traj.get("id", f"session-{i}"))
    pts = [k for k, m in enumerate(msgs) if m["role"] == "assistant" and k > 0]
    if msgs and msgs[-1]["role"] in ("tool", "user"):
        pts.append(len(msgs))  # final call at the full recorded length
    if a.max_turns > 0:
        pts = pts[-a.max_turns:]
    for k in pts:
        out = reply_tokens(msgs[k]) if k < len(msgs) else mean_out
        row = {"session_id": sid, "messages": msgs[:k],
               "output_length": out_len(a, out)}
        if tools:
            row["tools"] = tools
        yield row


def to_multi_turn(i, traj, a, mean_out):
    msgs, tools = traj["messages"], traj.get("tools") or None
    turns, pending = [], []
    for k, m in enumerate(msgs):
        if m["role"] == "system":
            turns.append({"role": "system", "text": text_of(m)})
        elif m["role"] in ("user", "tool"):
            t = text_of(m)
            pending.append(t if m["role"] == "user" else f"[{m.get('name', 'tool')} result]\n{t}")
        elif m["role"] == "assistant" and pending:
            turns.append({"text": "\n\n".join(pending),
                          "output_length": out_len(a, reply_tokens(m))})
            pending = []
    if pending:
        turns.append({"text": "\n\n".join(pending), "output_length": out_len(a, mean_out)})
    sys_t = [t for t in turns if t.get("role") == "system"]
    body = [t for t in turns if t.get("role") != "system"]
    if a.max_turns > 0 and len(body) > a.max_turns:
        # Resume window: fold the earlier recorded history (including the recorded
        # assistant replies) into the first kept turn as text, so the first request
        # still carries the full context, then replay the last K turns live.
        cut = len(msgs) - 1
        seen = 0
        for k in range(len(msgs) - 1, -1, -1):  # find where the last K user/tool groups start
            if msgs[k]["role"] in ("user", "tool") and (k == 0 or msgs[k - 1]["role"] not in ("user", "tool")):
                seen += 1
                if seen == a.max_turns:
                    cut = k
                    break
        hist = []
        for m in msgs[:cut]:
            if m["role"] == "system":
                continue
            t = text_of(m)
            if m["role"] == "assistant":
                calls = "\n".join(json.dumps(tc.get("function", tc), ensure_ascii=False) for tc in m.get("tool_calls") or [])
                t = "\n".join(x for x in (t, calls) if x)
            hist.append(f"[{m['role'] if m['role'] != 'tool' else m.get('name', 'tool') + ' result'}]\n{t}")
        body = body[-a.max_turns:]
        body[0] = dict(body[0], text="\n\n".join(hist + [body[0]["text"]]))
    turns = sys_t + body
    if tools:
        for t in turns:
            if t.get("role") != "system":
                t["extra"] = {"tools": tools}
    yield {"session_id": str(traj.get("id", f"session-{i}")), "turns": turns}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("input")
    p.add_argument("--out", required=True)
    p.add_argument("--format", choices=["mooncake", "multi_turn"], default="mooncake")
    p.add_argument("--max-turns", type=int, default=32)
    p.add_argument("--output-length", type=int, default=0)
    p.add_argument("--min-output", type=int, default=4096)
    p.add_argument("--max-output", type=int, default=16384)
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--strict", action="store_true")
    a = p.parse_args()

    trajs = []
    with open(a.input) as f:
        for line in f:
            if line.strip():
                try:
                    trajs.append(json.loads(line))
                except json.JSONDecodeError as e:
                    sys.exit(f"line {len(trajs) + 1} is not valid JSON: {e}")
                if a.limit and len(trajs) >= a.limit:
                    break
    good, skipped = [], []
    for i, t in enumerate(trajs):
        probs = check(t) if isinstance(t, dict) else ["line is not a JSON object"]
        if probs:
            sid = t.get("id", f"line {i + 1}") if isinstance(t, dict) else f"line {i + 1}"
            if a.strict:
                sys.exit(f"session {sid}: {'; '.join(probs)}")
            skipped.append((sid, probs))
        else:
            good.append(t)
    for sid, probs in skipped[:20]:
        print(f"skipped {sid}: {'; '.join(probs)}", file=sys.stderr)
    if len(skipped) > 20:
        print(f"... and {len(skipped) - 20} more skipped", file=sys.stderr)
    if not good:
        sys.exit("no usable sessions")
    trajs = good
    lens = [reply_tokens(m) for t in trajs for m in t["messages"] if m["role"] == "assistant"]
    mean_out = int(statistics.mean(lens)) if lens else 256
    conv = to_mooncake if a.format == "mooncake" else to_multi_turn

    rows = sessions = 0
    with open(a.out, "w") as f:
        for i, t in enumerate(trajs):
            sessions += 1
            for r in conv(i, t, a, mean_out):
                f.write(json.dumps(r, ensure_ascii=False) + "\n"); rows += 1
    kind = "mooncake_trace" if a.format == "mooncake" else "multi_turn"
    print(f"{sessions} sessions, {rows} rows -> {a.out}  (--custom-dataset-type {kind})"
          + (f"; {len(skipped)} sessions skipped" if skipped else ""))


if __name__ == "__main__":
    main()
