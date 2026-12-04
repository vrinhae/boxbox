"""Ask an LLM a question about the race and let it use the query tools.

This is the basic tool-use loop every agent will build on:
  1. send the question plus the tool list
  2. if the LLM asks for tools, run them and send the results back
  3. repeat until it answers in plain text; the last of max_rounds offers no tools,
     so the LLM has to answer with what it has
Every LLM reply is logged as agent_msg and every tool run as tool_call.

Run it (uses the fake race until data/state.py lands):
    python -m agents.ask "What tyres is VER on?"
    python -m agents.ask "Who has pitted so far?" --lap 14
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from data.schema import LapSnapshot
from tools.jsonl_log import DEFAULT_LOG_DIR, log_event
from tools.registry import TOOL_SPECS, run_tool

SYSTEM_PROMPT = (
    "You are an F1 race engineer's assistant. It is the end of lap {lap} of {total} in {race}; "
    "you work for {ego}. Use the tools to look up data instead of guessing, and answer briefly."
)


RETRY_DELAYS = (2.0, 6.0)   # seconds before the 2nd and 3rd attempt on a rate limit or server error


def _transient(e: Exception) -> bool:
    status = getattr(e, "status_code", None)
    return (status is not None and (status == 429 or status >= 500)) or type(e).__name__ in (
        "RateLimitError", "APIConnectionError", "APITimeoutError", "InternalServerError")


def _create(client, **kw):
    """chat.completions.create, retried on 429/5xx/connection errors; anything else is raised."""
    for attempt, delay in enumerate((*RETRY_DELAYS, None)):
        try:
            return client.chat.completions.create(**kw)
        except Exception as e:      # noqa: BLE001  classified below
            if delay is None or not _transient(e):
                raise
            time.sleep(delay)


def ask(
    question: str,
    snap: LapSnapshot,
    *,
    client=None,
    model: str | None = None,
    agent: str = "Assistant",
    run_id: str | None = None,
    log_dir: Path | str = DEFAULT_LOG_DIR,
    max_rounds: int = 5,
    system: str | None = None,
    tools: list[str] | None = None,
    log_fields: dict | None = None,
    library=None,
) -> str:
    """Answer `question` about `snap`. system replaces the default instructions (agents
    pass their role), used as given. tools limits which tools the LLM sees (default: all;
    [] for none). log_fields are added to every agent_msg this call logs (e.g. send-back round)."""
    specs = TOOL_SPECS if tools is None else [t for t in TOOL_SPECS if t["function"]["name"] in tools]
    if client is None or model is None:
        from agents.llm import default_model, get_client
        client = client or get_client()
        model = model or default_model()

    messages = [
        {"role": "system", "content": system or SYSTEM_PROMPT.format(
            lap=snap.lap, total=snap.total_laps, race=snap.race_id, ego=snap.ego_driver)},
        {"role": "user", "content": question},
    ]

    for round_ in range(1, max_rounds + 1):
        final = round_ == max_rounds
        # On the last round the tools stay listed (the history contains tool calls),
        # but tool_choice="none" makes the LLM answer with what it already has.
        extra = {"tool_choice": "none"} if final else {}
        if specs:
            extra["tools"] = specs
        else:
            extra.pop("tool_choice", None)
        reply = _create(client, model=model, messages=messages, **extra)
        msg = reply.choices[0].message
        calls = msg.tool_calls or []
        usage = getattr(reply, "usage", None)  # some OpenRouter providers omit it
        log_event(snap.race_id, snap.lap, "agent_msg", run_id=run_id, log_dir=log_dir,
                  agent=agent, round=round_, model=model, content=msg.content,
                  tool_calls=[c.function.name for c in calls],
                  tokens_in=getattr(usage, "prompt_tokens", None),
                  tokens_out=getattr(usage, "completion_tokens", None), **(log_fields or {}))

        if not calls:
            return msg.content or ""
        if final:
            # Provider ignored tool_choice. Don't run tools whose results could never be sent back.
            break

        # Echo the assistant's tool request back, then answer each call with its result.
        messages.append({
            "role": "assistant",
            "content": msg.content,
            "tool_calls": [
                {"id": c.id, "type": "function", "function": {"name": c.function.name, "arguments": c.function.arguments}}
                for c in calls
            ],
        })
        for c in calls:
            try:
                args = json.loads(c.function.arguments or "{}")
            except json.JSONDecodeError:
                result = {"error": f"arguments were not valid JSON: {c.function.arguments!r}"}
            else:
                result = run_tool(c.function.name, args, snap, agent=agent, run_id=run_id, log_dir=log_dir,
                                  library=library, allowed={t["function"]["name"] for t in specs})
            messages.append({"role": "tool", "tool_call_id": c.id, "content": json.dumps(result)})

    return f"(no answer after {max_rounds} rounds of tool calls)"


def main() -> None:
    from tests.fixtures.fake_snapshot import FAKE_LAPS, fake_snapshot

    p = argparse.ArgumentParser(description="Ask the LLM about the (fake) race.")
    p.add_argument("question")
    p.add_argument("--lap", type=int, default=FAKE_LAPS)
    p.add_argument("--run-id", default="ask_demo")
    a = p.parse_args()

    snap = fake_snapshot(a.lap)
    print(ask(a.question, snap, run_id=a.run_id))
    print(f"\nlogged to {DEFAULT_LOG_DIR / (a.run_id + '.jsonl')}")


if __name__ == "__main__":
    main()
