"""Stage 4: measure what the cache saves.

    python -m scamshield.eval.eval_cache

Runs the same scam messages twice through the full pipeline:
  pass 1: cold cache (every message is a miss)
  pass 2: warm cache (every message is an exact hit)
and then a third pass with lightly reworded messages to see whether the semantic cache helps.
Report the average latency of each pass and the cache counters in your decision log.
"""
import statistics

from ..data import load_seed
from ..pipeline import ScamShieldPipeline


def run_pass(pipeline: ScamShieldPipeline, messages: list[str]) -> float:
    latencies = [pipeline.check_message(message)["latency_ms"] for message in messages]
    return statistics.mean(latencies)


def reword(message: str) -> str:
    """A crude paraphrase for the demo. Write better ones by hand for a real measurement."""
    return "Please note: " + message.replace("immediately", "right now").replace("Dear customer", "Dear user")


def main() -> None:
    pipeline = ScamShieldPipeline()
    seed = load_seed()
    messages = seed[seed["label"] == "scam"]["message"].head(30).tolist()

    cold = run_pass(pipeline, messages)
    warm = run_pass(pipeline, messages)
    reworded = run_pass(pipeline, [reword(m) for m in messages])

    print(f"cold cache   : {cold:8.1f} ms average")
    print(f"warm cache   : {warm:8.1f} ms average (exact hits)")
    print(f"reworded     : {reworded:8.1f} ms average (semantic hits possible)")
    print(f"cache stats  : {pipeline.cache.stats}")


if __name__ == "__main__":
    main()
