"""Run the installed RoboTwin evaluator with the current Consis websocket policy.

All native assets/configs stay in RoboTwin; policy code and results stay here.
"""

# ruff: noqa: SLF001

import argparse
from datetime import datetime
import importlib.util
import json
import logging
import os
from pathlib import Path
import random
import sys
import time
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[2]


def write_results(path, metadata, episodes, *, status):
    successes = sum(record["success"] for record in episodes)
    result = {
        **metadata,
        "status": status,
        "episodes": episodes,
        "total_episodes": len(episodes),
        "total_successes": successes,
        "success_rate": successes / len(episodes) if episodes else None,
        "updated_at": datetime.now(ZoneInfo("Asia/Shanghai")).isoformat(),
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(result, indent=2) + "\n")
    temporary.replace(path)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--robotwin-root", type=Path, default=Path(os.environ.get("ROBOTWIN_ROOT", ROOT / "third_party/RoboTwin"))
    )
    parser.add_argument("--task", required=True)
    parser.add_argument("--setting", choices=("clean", "randomized"), required=True)
    parser.add_argument("--episodes", type=int, default=100)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=58686)
    parser.add_argument("--replan-steps", type=int, default=50)
    parser.add_argument("--instruction-type", choices=("seen", "unseen"), default="unseen")
    parser.add_argument("--checkpoint-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--save-video", action=argparse.BooleanOptionalAction, default=True)
    args = parser.parse_args()
    if args.episodes < 1 or args.seed < 0 or args.replan_steps < 1:
        parser.error("episodes/replan-steps must be positive and seed nonnegative")
    robotwin_root = args.robotwin_root.resolve()
    output = args.output_dir.resolve()
    checkpoint = args.checkpoint_dir.resolve()
    metadata = {
        "task": args.task,
        "setting": args.setting,
        "task_config": f"demo_{args.setting}",
        "seed": args.seed,
        "episodes_requested": args.episodes,
        "replan_steps": args.replan_steps,
        "instruction_type": args.instruction_type,
        "checkpoint_dir": str(checkpoint),
        "robotwin_root": str(robotwin_root),
    }
    result_path = output / "results.json"
    episodes = []
    if result_path.exists():
        previous = json.loads(result_path.read_text())
        if any(previous.get(key) != value for key, value in metadata.items()):
            raise ValueError("Saved evaluation configuration differs; select another output directory")
        episodes = previous["episodes"]
        if [row["episode_index"] for row in episodes] != list(range(len(episodes))):
            raise ValueError("Invalid saved episode indices")
        if len(episodes) > args.episodes:
            raise ValueError("Saved result contains more episodes than requested")
        if len(episodes) == args.episodes:
            if previous["status"] != "complete":
                write_results(result_path, previous, episodes, status="complete")
            logging.info("Already complete: %s", result_path)
            return
    write_results(result_path, metadata, episodes, status="running")

    sys.path[:0] = [
        str(ROOT / "examples/robotwin"),
        str(ROOT / "packages/openpi-client/src"),
        str(robotwin_root),
        str(robotwin_root / "script"),
        str(robotwin_root / "description/utils"),
    ]
    os.chdir(robotwin_root)
    spec = importlib.util.spec_from_file_location("native_robotwin_eval", robotwin_root / "script/eval_policy.py")
    evaluator = importlib.util.module_from_spec(spec)
    try:
        spec.loader.exec_module(evaluator)
    except BaseException:
        write_results(result_path, metadata, episodes, status="interrupted")
        raise
    native_class = evaluator.class_decorator
    native_dispatch = evaluator.eval_function_decorator
    native_eval = evaluator.eval_policy
    native_descriptions = evaluator.generate_episode_descriptions
    session = datetime.now(ZoneInfo("Asia/Shanghai")).strftime("%Y%m%d_%H%M%S")
    # Native main constructs only its evaluation result directory through Path.
    evaluator.Path = lambda _path: output / "native" / session

    def make_task(task_name):
        env = native_class(task_name)
        setup = env.setup_demo

        def setup_demo(*positional, **kwargs):
            env._consis_episode_seed = int(kwargs["seed"])
            random.seed(env._consis_episode_seed)
            return setup(*positional, **kwargs)

        env.setup_demo = setup_demo
        return env

    def dispatch(policy_name, operation):
        function = native_dispatch(policy_name, operation)
        if operation == "get_model":

            def get_model(usr_args):
                model = function(usr_args)
                metadata["server_metadata"] = model.metadata
                write_results(result_path, metadata, episodes, status="running")
                return model

            return get_model
        if operation != "eval":
            return function

        def evaluate(env, model, observation):
            function(env, model, observation)
            if env.eval_success or env.take_action_cnt >= env.step_lim:
                episodes.append(
                    {
                        "episode_index": len(episodes),
                        "seed": env._consis_episode_seed,
                        "success": bool(env.eval_success),
                        "action_steps": int(env.take_action_cnt),
                        "inference_count": model.inference_count,
                        "instruction": str(env.get_instruction()),
                    }
                )
                result = write_results(result_path, metadata, episodes, status="running")
                logging.info(
                    "Progress %s/%s: %s/%s episodes, %s successes (%.1f%%)",
                    args.setting,
                    args.task,
                    len(episodes),
                    args.episodes,
                    result["total_successes"],
                    100 * result["success_rate"],
                )

        return evaluate

    def resume_eval(task_name, env, sim_args, model, st_seed, test_num, video_size=None, instruction_type=None):
        if not args.save_video:
            sim_args.pop("eval_video_save_dir", None)
        # Preserve native instruction sampling's total number of descriptions on resume.
        evaluator.generate_episode_descriptions = lambda task, infos, _count: native_descriptions(
            task, infos, args.episodes
        )
        previous_count = len(episodes)
        start_seed = episodes[-1]["seed"] + 1 if episodes else st_seed
        ended_seed, _successes = native_eval(
            task_name,
            env,
            sim_args,
            model,
            start_seed,
            test_num=test_num - previous_count,
            video_size=video_size,
            instruction_type=instruction_type,
        )
        if len(episodes) != test_num:
            raise RuntimeError("Native evaluator returned without recording all requested episodes")
        return ended_seed, sum(record["success"] for record in episodes)

    evaluator.class_decorator = make_task
    evaluator.eval_function_decorator = dispatch
    evaluator.eval_policy = resume_eval
    usr_args = {
        "policy_name": "consis_ws_client",
        "task_name": args.task,
        "task_config": metadata["task_config"],
        "ckpt_setting": f"consis_{checkpoint.name}",
        "seed": args.seed,
        "instruction_type": args.instruction_type,
        "test_num": args.episodes,
        "host": args.host,
        "port": args.port,
        "replan_steps": args.replan_steps,
        "checkpoint_dir": str(checkpoint),
    }
    started = time.monotonic()
    try:
        evaluator.main(usr_args)
        metadata["last_run_seconds"] = time.monotonic() - started
        write_results(result_path, metadata, episodes, status="complete")
    except BaseException:
        write_results(result_path, metadata, episodes, status="interrupted")
        raise
    print(f"Saved complete results: {result_path}", flush=True)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    main()
