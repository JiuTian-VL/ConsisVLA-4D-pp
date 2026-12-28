"""Regressions for RoboTwin camera order, per-action history and output dimensions."""

import numpy as np
import pytest

from examples.robotwin.consis_ws_client.deploy_policy import CAMERAS
from examples.robotwin.consis_ws_client.deploy_policy import ConsisRoboTwinModel
from examples.robotwin.consis_ws_client.deploy_policy import eval as evaluate
from examples.robotwin.main import write_results
from examples.robotwin.summarize import summarize


def observation(step):
    return {
        "joint_action": {"vector": np.full(14, step, dtype=np.float32)},
        "observation": {
            name: {"rgb": np.full((24, 32, 3), step + 30 * index, dtype=np.uint8)}
            for index, (name, _, _) in enumerate(CAMERAS)
        },
    }


class Client:
    def __init__(self):
        self.inputs = []
        self.metadata = {
            "consis_model": True,
            "num_views": 3,
            "video_history_frames": 10,
            "action_horizon": 50,
            "checkpoint_dir": "/checkpoint/10000",
        }

    def get_server_metadata(self):
        return self.metadata

    def infer(self, value):
        self.inputs.append(value)
        return {"actions": np.zeros((50, 14), dtype=np.float32)}


def test_every_executed_action_contributes_one_history_frame_without_duplicate_boundaries():
    client = Client()
    model = ConsisRoboTwinModel({"replan_steps": 5}, client=client)

    class Environment:
        take_action_cnt = 0
        step_lim = 20
        eval_success = False

        def get_instruction(self):
            return "press the stapler"

        def get_obs(self):
            return observation(self.take_action_cnt)

        def take_action(self, action, *, action_type):
            assert action.shape == (14,)
            assert action_type == "qpos"
            self.take_action_cnt += 1
            self.eval_success = self.take_action_cnt == 7

    env = Environment()
    evaluate(env, model, env.get_obs())
    assert env.take_action_cnt == 5
    evaluate(env, model, env.get_obs())
    assert env.eval_success
    assert model.executed_steps == 7
    assert model.inference_count == 2
    for index, (_, image_key, view) in enumerate(CAMERAS):
        assert len(model.history[view]) == 8  # Initial observation + 7 executed steps.
        np.testing.assert_array_equal(client.inputs[0]["images"][image_key], 30 * index)
        np.testing.assert_array_equal(
            client.inputs[1]["video_history"][view][:, 0, 128, 128],
            np.array([0, 1, 2, 3, 4, 5, 5, 5, 5, 5]) + 30 * index,
        )
    np.testing.assert_array_equal(client.inputs[1]["state"], 5)
    model.reset_model()
    assert model.latest is None
    assert all(not frames for frames in model.history.values())


def test_client_presizing_matches_training_history_transform():
    from openpi.policies.consis_policy import ConsisRoboTwinInputs

    client = Client()
    model = ConsisRoboTwinModel({}, client=client)
    rng = np.random.default_rng(8)
    obs = observation(0)
    for camera, _, _ in CAMERAS:
        obs["observation"][camera]["rgb"] = rng.integers(0, 256, (48, 64, 3), dtype=np.uint8)
    model.observe(obs)
    model.get_action("test instruction")
    supplied = client.inputs[-1]
    reference = dict(supplied)
    reference["video_history"] = {
        view: np.repeat(supplied["images"][key][None], 10, axis=0) for _, key, view in CAMERAS
    }
    transform = ConsisRoboTwinInputs()
    actual, expected = transform(supplied), transform(reference)
    for _, _, view in CAMERAS:
        np.testing.assert_array_equal(actual["video_history"][view], expected["video_history"][view])
        assert actual["image_patch_masks"][view].sum() == 192


def test_client_rejects_wrong_checkpoint_and_padded_actions():
    client = Client()
    with pytest.raises(ValueError, match="checkpoint"):
        ConsisRoboTwinModel({"checkpoint_dir": "/checkpoint/5000"}, client=client)
    model = ConsisRoboTwinModel({}, client=client)
    model.observe(observation(0))
    client.infer = lambda _value: {"actions": np.zeros((50, 32), dtype=np.float32)}
    with pytest.raises(ValueError, match="absolute qpos"):
        model.get_action("instruction")


def test_progress_and_summary_keep_settings_and_episode_counts(tmp_path):
    for setting, successes in (("clean", [True, False]), ("randomized", [True])):
        metadata = {"setting": setting, "task": "press_stapler", "episodes_requested": 2}
        episodes = [{"episode_index": i, "success": value} for i, value in enumerate(successes)]
        write_results(tmp_path / setting / "press_stapler/results.json", metadata, episodes, status="running")
    totals = summarize(tmp_path)
    assert totals["clean"] == {"completed": 2, "successes": 1, "success_rate": 0.5}
    assert totals["randomized"] == {"completed": 1, "successes": 1, "success_rate": 1.0}
    assert (tmp_path / "summary.csv").is_file()


def test_completed_run_skips_simulator_import(monkeypatch, tmp_path):
    import json
    import sys

    from examples.robotwin.main import main

    robotwin = tmp_path / "robotwin"
    output = tmp_path / "results"
    metadata = {
        "task": "press_stapler",
        "setting": "clean",
        "task_config": "demo_clean",
        "seed": 0,
        "episodes_requested": 1,
        "replan_steps": 50,
        "instruction_type": "unseen",
        "checkpoint_dir": str((tmp_path / "checkpoint").resolve()),
        "robotwin_root": str(robotwin.resolve()),
    }
    path = output / "results.json"
    write_results(path, metadata, [{"episode_index": 0, "seed": 100000, "success": True}], status="complete")
    original = path.read_bytes()
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "main",
            "--robotwin-root",
            str(robotwin),
            "--task",
            "press_stapler",
            "--setting",
            "clean",
            "--episodes",
            "1",
            "--checkpoint-dir",
            str(tmp_path / "checkpoint"),
            "--output-dir",
            str(output),
        ],
    )
    main()  # This root intentionally has no simulator code.
    assert path.read_bytes() == original
    assert json.loads(path.read_text())["status"] == "complete"


def test_native_runner_resumes_episode_seeds_and_preserves_instruction_candidate_count(monkeypatch, tmp_path):
    import json
    import sys
    from types import SimpleNamespace

    from examples.robotwin import main as runner

    robotwin = tmp_path / "robotwin"
    robotwin.mkdir()
    monkeypatch.chdir(tmp_path)
    output = tmp_path / "results"
    checkpoint = tmp_path / "checkpoint"
    metadata = {
        "task": "press_stapler",
        "setting": "clean",
        "task_config": "demo_clean",
        "seed": 0,
        "episodes_requested": 2,
        "replan_steps": 50,
        "instruction_type": "unseen",
        "checkpoint_dir": str(checkpoint),
        "robotwin_root": str(robotwin),
    }
    saved = {"episode_index": 0, "seed": 100000, "success": False}
    path = output / "results.json"
    write_results(path, metadata, [saved], status="interrupted")
    seeds, description_counts = [], []

    class Environment:
        step_lim = 1

        def setup_demo(self, *, seed):
            seeds.append(seed)
            self.take_action_cnt = 0
            self.eval_success = False

        def get_instruction(self):
            return "instruction"

    def evaluate(env, model, _obs):
        env.take_action_cnt += 1
        env.eval_success = True
        model.inference_count += 1

    def dispatch(_policy, operation):
        if operation == "get_model":
            return lambda _args: SimpleNamespace(metadata={"checkpoint_dir": str(checkpoint)}, inference_count=0)
        return evaluate

    def native_eval(task_name, env, _args, model, start, *, test_num, **_kwargs):
        for seed in range(start, start + test_num):
            env.setup_demo(seed=seed)
            fake.generate_episode_descriptions(task_name, [], test_num)
            fake.eval_function_decorator("consis_ws_client", "eval")(env, model, None)
        return start + test_num, test_num

    def native_main(args):
        env = fake.class_decorator(args["task_name"])
        model = fake.eval_function_decorator("consis_ws_client", "get_model")(args)
        fake.eval_policy(args["task_name"], env, {}, model, 100000, test_num=args["test_num"])

    fake = SimpleNamespace(
        class_decorator=lambda _task: Environment(),
        eval_function_decorator=dispatch,
        eval_policy=native_eval,
        main=native_main,
        generate_episode_descriptions=lambda _task, _infos, count: description_counts.append(count),
    )
    spec = SimpleNamespace(loader=SimpleNamespace(exec_module=lambda _module: None))
    monkeypatch.setattr(runner.importlib.util, "spec_from_file_location", lambda *_args: spec)
    monkeypatch.setattr(runner.importlib.util, "module_from_spec", lambda _spec: fake)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "main",
            "--robotwin-root",
            str(robotwin),
            "--task",
            "press_stapler",
            "--setting",
            "clean",
            "--episodes",
            "2",
            "--checkpoint-dir",
            str(checkpoint),
            "--output-dir",
            str(output),
        ],
    )
    runner.main()
    result = json.loads(path.read_text())
    assert seeds == [100001]
    assert description_counts == [2]
    assert result["episodes"][0] == saved
    assert result["episodes"][1]["seed"] == 100001
    assert result["total_episodes"] == 2
    assert result["total_successes"] == 1
    assert result["status"] == "complete"
