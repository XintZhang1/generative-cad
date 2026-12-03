"""Compare two message layouts on the same real native snapshot and one shared encoding."""

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path

from cad_decision_loop import DecisionLoop, INSTRUCTION
from cad_environment import CadEnvironment
from deepseek_api import DeepSeek, ProviderError
from environment_codec import authored_frame, decision_input, digest, feedback_request, wire_messages
from environment_trace import initial
from quality.work_orders import ORDERS, document


def run(names):
    provider = DeepSeek()
    # Both experimental layouts receive the same explicit interpretation of the encoding.
    common = INSTRUCTION.replace("your immediately preceding assistant message is the verbatim environment code.",
                                 "the verbatim environment code is in its code field or your immediately preceding assistant message.")
    for i, name in enumerate(names):
        env = CadEnvironment(document(name))
        loop = DecisionLoop(env, provider)
        messages = initial(common, loop.observe())
        request, parent, evidence, _ = feedback_request(messages, 0)
        encoded = provider.encode_feedback(request)
        memory = authored_frame(0, parent, evidence, encoded.content)
        layouts = {"rewrapped": [*messages, memory], "compiled": wire_messages(decision_input(request, memory))}
        order = list(layouts) if i % 2 == 0 else list(reversed(layouts))
        row = {"work_order": name, "order": order, "evidence": evidence,
               "encoder_request_sha256": encoded.receipt["wire_sha256"], "encoding_link": json.loads(memory["content"])["link"],
               "encoder": encoded.receipt, "arms": {}}
        for layout in order:
            try:
                turn = provider._complete(layouts[layout], encoding=False)
            except ProviderError as exc:
                row["arms"][layout] = {"receipt": exc.receipt, "error": type(exc).__name__,
                                       "request_sha256": digest(layouts[layout])}
                continue
            action = turn.action
            try:
                if action["kind"] == "inspect":
                    env.inspect(env.initial, action)
                elif action["kind"] == "finish":
                    env.finish(env.initial)
                elif action["kind"] in {"ask", "search_knowledge"}:
                    raise ValueError("No native CAD action")
                else:
                    env.apply(env.initial, action)
                verdict = "native_checked"
            except (ValueError, TypeError, KeyError, RuntimeError) as exc:
                verdict = type(exc).__name__ + ": " + str(exc)
            row["arms"][layout] = {"receipt": turn.receipt, "decision": action, "native": verdict,
                                   "request_sha256": digest(layouts[layout])}
        yield row


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("orders", nargs="+", choices=list(ORDERS))
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    report = {"started_utc": datetime.now(timezone.utc).isoformat(), "pairs": []}
    for result in run(args.orders):
        report["pairs"].append(result)
        args.out.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf8")
        print(result["work_order"], [result["arms"][k]["receipt"]["prompt_cache_hit_tokens"]
                                      for k in ("rewrapped", "compiled")], flush=True)
