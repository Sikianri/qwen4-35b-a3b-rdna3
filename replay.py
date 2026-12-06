"""Render a portable engine configuration, replay three requests, or verify released results."""
import argparse
import json
import math
import statistics
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent
TASKS = ("arrays", "sql", "schedule")


def read_json(name):
    return json.loads((ROOT / name).read_text(encoding="utf-8"))


def configure(args):
    args.run.mkdir(parents=True, exist_ok=True)
    replacements = {
        "@BIN@": args.bin.resolve(), "@MODELS@": args.models.resolve(),
        "@PACKED@": args.packed.resolve(), "@RUN@": args.run.resolve(),
    }

    def substitute(item):
        if isinstance(item, dict):
            return {key: substitute(value) for key, value in item.items()}
        if isinstance(item, list):
            return [substitute(value) for value in item]
        if isinstance(item, str):
            for placeholder, path in replacements.items():
                item = item.replace(placeholder, str(path))
        return item

    data = substitute(read_json("engine-template.json"))
    for flag in ("--spec", "--draft-cap"):
        data["args"][data["args"].index(flag) + 1] = str(args.width)
    if args.production:
        data["env"].update(STRATA_VERIFY_DEVICE_HITS="1", STRATA_ROUTE_WIN="1")
    print(json.dumps(data, indent=2, ensure_ascii=False))


def replay(args):
    requests = read_json("requests.json")[args.sample]
    results = {}
    for task, body in requests.items():
        request = urllib.request.Request(
            args.endpoint, data=json.dumps(body, ensure_ascii=False).encode(),
            headers={"Content-Type": "application/json"},
        )
        timing = None
        started = time.perf_counter()
        with urllib.request.urlopen(request, timeout=180) as response:
            for line in response:
                if not line.startswith(b"data:"):
                    continue
                payload = line[5:].strip()
                if payload == b"[DONE]":
                    break
                event = json.loads(payload)
                if event.get("timings"):
                    timing = event["timings"]
        if not timing or not timing.get("predicted_per_second"):
            raise RuntimeError(f"{task}: missing engine timings")
        if task != "warm_prefix":
            results[task] = {"wall_s": time.perf_counter() - started, "timings": timing}
    print(json.dumps({
        "tasks": results, "three_task_decode_tps": statistics.geometric_mean(
            results[task]["timings"]["predicted_per_second"] for task in TASKS
        ),
    }, indent=2, ensure_ascii=False))


def verify(_args):
    evidence = read_json("evidence.json")
    for run in ("width6_default", "width6_greedy"):
        result = evidence[run]
        arms = ("baseline", "candidate")
        rates = []
        for task in TASKS:
            pair = result["tasks"][task]
            first, second = (pair["requests"][arm][0] for arm in arms)
            for key in ("prompt_sha256", "tools_sha256"):
                if not first[key] or first[key] != second[key]:
                    raise ValueError(f"{run} {task}: mismatched {key}")
            a, b = first["timings"], second["timings"]
            for key in ("cache_n", "prompt_n"):
                if a[key] != b[key]:
                    raise ValueError(f"{run} {task}: mismatched {key}")
            if [a["predicted_per_second"], b["predicted_per_second"]] != pair["decode_tps"]:
                raise ValueError(f"{run} {task}: mismatched rate")
            rates.append(pair["decode_tps"])
        before, after = (statistics.geometric_mean(values) for values in zip(*rates))
        if not math.isclose(before, result["baseline_tps"]) or not math.isclose(after, result["candidate_tps"]):
            raise ValueError(f"{run}: inconsistent headline throughput")
        print(f"{run}: {before:.2f} → {after:.2f} token/s (+{(after / before - 1) * 100:.1f}%)")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(required=True)
    config = sub.add_parser("config")
    for name in ("bin", "models", "packed", "run"):
        config.add_argument(f"--{name}", type=Path, required=True)
    config.add_argument("--width", choices=(3, 4, 6), type=int, required=True)
    config.add_argument("--production", action="store_true")
    config.set_defaults(action=configure)
    runner = sub.add_parser("run")
    runner.add_argument("--sample", choices=("default", "greedy"), required=True)
    runner.add_argument("--endpoint", default="http://127.0.0.1:18097/v1/chat/completions")
    runner.set_defaults(action=replay)
    sub.add_parser("verify").set_defaults(action=verify)
    args = parser.parse_args()
    args.action(args)


if __name__ == "__main__":
    main()
