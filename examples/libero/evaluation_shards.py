"""Episode partitioning and strict result merging, without simulator dependencies."""

import argparse
import json
import pathlib

SHARD_METADATA_KEYS = ("task_suite_name", "seed", "num_tasks", "num_trials_per_task", "num_shards", "shard_id")


def episode_indices(task_id, num_trials, num_shards, shard_id):
    if num_trials < 1 or num_shards < 1 or not 0 <= shard_id < num_shards:
        raise ValueError("Require positive trials/shards and 0 <= shard_id < num_shards.")
    # Keep the original task/initial-state IDs; distribute adjacent episodes across workers.
    start = (shard_id - task_id * num_trials) % num_shards
    return range(start, num_trials, num_shards)


def write_results(path, metadata, episodes):
    successes = sum(record["success"] for record in episodes)
    result = dict(metadata)
    result.update(
        episodes=episodes,
        total_episodes=len(episodes),
        total_successes=successes,
        total_errors=sum(record.get("error") is not None for record in episodes),
        success_rate=successes / len(episodes) if episodes else None,
    )
    if path:
        path = pathlib.Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(path.suffix + ".tmp")
        temporary.write_text(json.dumps(result, indent=2) + "\n")
        temporary.replace(path)
    return result


def validate_shard_records(shard, *, require_complete=False):
    """Accept partial shards, rejecting records that could skip unrelated episodes."""
    for key in SHARD_METADATA_KEYS:
        if key not in shard:
            raise ValueError(f"Shard metadata is missing {key}.")
    episode_indices(0, shard["num_trials_per_task"], shard["num_shards"], shard["shard_id"])
    total = shard["num_tasks"] * shard["num_trials_per_task"]
    expected = set(range(shard["shard_id"], total, shard["num_shards"]))
    records = shard["episodes"]
    seen = set()
    for record in records:
        global_id = record["global_episode_id"]
        if global_id in seen or global_id not in expected:
            raise ValueError("Shard has duplicate or misplaced episodes.")
        task, episode = record["task_id"], record["episode_idx"]
        if not 0 <= task < shard["num_tasks"] or not 0 <= episode < shard["num_trials_per_task"]:
            raise ValueError("Episode coordinates are out of bounds.")
        if global_id != task * shard["num_trials_per_task"] + episode:
            raise ValueError("Episode coordinates do not match the global episode ID.")
        if record.get("seed", shard["seed"]) != shard["seed"] or not isinstance(record["success"], bool):
            raise ValueError("Shard episode seed or success flag is invalid.")
        seen.add(global_id)
    if require_complete and seen != expected:
        raise ValueError("Shard {} has missing episodes.".format(shard["shard_id"]))
    return expected - seen


def load_resume_results(path, metadata):
    """Load saved successes AND failures; never overwrite an absent/mismatched shard."""
    if not path:
        raise ValueError("Resuming requires results_path.")
    shard = json.loads(pathlib.Path(path).read_text())
    if any(shard.get(key) != metadata[key] for key in SHARD_METADATA_KEYS):
        raise ValueError("Shard evaluation configuration does not match the resume request.")
    validate_shard_records(shard)
    return shard["episodes"]


def plan_resume(paths, *, suite, seed, num_trials, num_shards):
    """Read-only preflight, shared by the launcher and dry runs."""
    total_remaining = 0
    seen = set()
    for path in paths:
        shard = json.loads(pathlib.Path(path).read_text())
        expected = {"task_suite_name": suite, "seed": seed, "num_trials_per_task": num_trials, "num_shards": num_shards}
        if any(shard.get(key) != value for key, value in expected.items()):
            raise ValueError("Shard evaluation configuration does not match the resume request.")
        if shard["shard_id"] in seen:
            raise ValueError("Duplicate shard IDs.")
        seen.add(shard["shard_id"])
        remaining = len(validate_shard_records(shard))
        total_remaining += remaining
        print("{} shard {}: {} saved, {} remaining".format(suite, shard["shard_id"], len(shard["episodes"]), remaining))
    print(f"{suite}: {total_remaining} episodes to resume")
    return total_remaining


def merge_results(paths, output):
    shards = [json.loads(pathlib.Path(path).read_text()) for path in paths]
    if not shards:
        raise ValueError("No shard results supplied.")
    first = shards[0]
    keys = ("task_suite_name", "seed", "num_tasks", "num_trials_per_task", "num_shards")
    metadata = {key: first[key] for key in keys}
    num_shards = first["num_shards"]
    if len(shards) != num_shards or {shard["shard_id"] for shard in shards} != set(range(num_shards)):
        raise ValueError("Missing or duplicate shard IDs.")
    episodes = []
    for shard in shards:
        if any(shard[key] != metadata[key] for key in keys):
            raise ValueError("Shard evaluation configurations do not match.")
        validate_shard_records(shard, require_complete=True)
        records = shard["episodes"]
        episodes.extend(records)
    episodes.sort(key=lambda record: record["global_episode_id"])
    result = write_results(output, metadata, episodes)
    print(
        "{}: {}/{} successes ({:.2%}), {} episode errors; {}".format(
            first["task_suite_name"],
            result["total_successes"],
            result["total_episodes"],
            result["success_rate"],
            result["total_errors"],
            output,
        )
    )
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output")
    parser.add_argument("--plan-resume", action="store_true")
    parser.add_argument("--suite", default="libero_10")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--num-trials", type=int, default=1)
    parser.add_argument("--num-shards", type=int, default=5)
    parser.add_argument("results", nargs="+")
    args = parser.parse_args()
    if args.plan_resume:
        plan_resume(
            args.results, suite=args.suite, seed=args.seed, num_trials=args.num_trials, num_shards=args.num_shards
        )
    else:
        if not args.output:
            parser.error("--output is required when merging")
        merge_results(args.results, args.output)
