import importlib.util
import json
import pathlib
import sys
import types

import numpy as np
import pytest

from examples.libero.evaluation_shards import episode_indices
from examples.libero.evaluation_shards import load_resume_results
from examples.libero.evaluation_shards import merge_results
from examples.libero.evaluation_shards import plan_resume
from examples.libero.evaluation_shards import validate_shard_records
from examples.libero.evaluation_shards import write_results


@pytest.mark.parametrize("num_shards", [1, 7, 8, 17, 501])
def test_partition_covers_every_initial_state_once(num_shards):
    groups = [
        [task * 50 + episode for task in range(10) for episode in episode_indices(task, 50, num_shards, shard)]
        for shard in range(num_shards)
    ]
    assert sorted(episode for group in groups for episode in group) == list(range(500))
    assert max(map(len, groups)) - min(map(len, groups)) <= 1
    for shard, group in enumerate(groups):
        assert all(episode % num_shards == shard for episode in group)


@pytest.mark.parametrize(("trials", "shards", "shard"), [(0, 7, 0), (50, 0, 0), (50, 7, -1), (50, 7, 7)])
def test_reject_invalid_partition(trials, shards, shard):
    with pytest.raises(ValueError, match="Require positive"):
        episode_indices(0, trials, shards, shard)


def _results(tmp_path):
    paths = []
    for shard in range(7):
        records = [
            {
                "global_episode_id": task * 50 + episode,
                "task_id": task,
                "episode_idx": episode,
                "success": (task * 50 + episode) % 3 == 0,
                "error": None,
            }
            for task in range(10)
            for episode in episode_indices(task, 50, 7, shard)
        ]
        metadata = {
            "task_suite_name": "libero_10",
            "seed": 7,
            "num_tasks": 10,
            "num_trials_per_task": 50,
            "num_shards": 7,
            "shard_id": shard,
        }
        path = tmp_path / f"shard_{shard}.json"
        write_results(path, metadata, records)
        paths.append(path)
    return paths


def test_merge_uses_episode_counts_and_sorts(tmp_path):
    result = merge_results(list(reversed(_results(tmp_path))), tmp_path / "summary.json")
    assert result["total_episodes"] == 500
    assert result["total_successes"] == 167
    assert result["success_rate"] == 167 / 500
    assert [record["global_episode_id"] for record in result["episodes"]] == list(range(500))


@pytest.mark.parametrize(
    "corruption",
    ["missing_shard", "duplicate_shard", "missing_episode", "duplicate_episode", "wrong_config", "wrong_coordinates"],
)
def test_merge_rejects_incomplete_or_inconsistent_results(tmp_path, corruption):
    paths = _results(tmp_path)
    shard = json.loads(paths[0].read_text())
    if corruption == "missing_shard":
        paths.pop()
    elif corruption == "duplicate_shard":
        paths[-1] = paths[0]
    elif corruption == "missing_episode":
        shard["episodes"].pop()
    elif corruption == "duplicate_episode":
        shard["episodes"][0] = shard["episodes"][1]
    elif corruption == "wrong_config":
        shard["seed"] += 1
    elif corruption == "wrong_coordinates":
        shard["episodes"][0]["episode_idx"] = 1
    paths[0].write_text(json.dumps(shard))
    with pytest.raises(ValueError, match="[Ss]hard|coordinates"):
        merge_results(paths, tmp_path / "summary.json")
    assert not (tmp_path / "summary.json").exists()


def test_resume_loads_failures_and_rejects_mismatched_config_without_writes(tmp_path):
    path = _results(tmp_path)[0]
    shard = json.loads(path.read_text())
    shard["episodes"] = shard["episodes"][:3]
    shard["episodes"][0].update(success=False, error="previous episode error")
    path.write_text(json.dumps(shard))
    original = path.read_bytes()
    assert load_resume_results(path, shard) == shard["episodes"]
    assert len(validate_shard_records(shard)) == len(range(0, 500, 7)) - 3
    wrong_config = dict(shard, seed=42)
    with pytest.raises(ValueError, match="configuration"):
        load_resume_results(path, wrong_config)
    with pytest.raises(FileNotFoundError):
        load_resume_results(tmp_path / "missing.json", shard)
    assert path.read_bytes() == original


def test_resume_plan_counts_only_missing_episodes_and_is_read_only(tmp_path):
    paths = _results(tmp_path)
    for path in paths:
        shard = json.loads(path.read_text())
        shard["episodes"] = shard["episodes"][:5]
        path.write_text(json.dumps(shard))
    originals = [path.read_bytes() for path in paths]
    assert plan_resume(paths, suite="libero_10", seed=7, num_trials=50, num_shards=7) == 465
    assert [path.read_bytes() for path in paths] == originals


@pytest.mark.parametrize("trials", [1, 5])
@pytest.mark.parametrize("video_failure", [False, True])
def test_eval_loop_sharded_and_unsharded_use_same_initial_states_and_history(
    monkeypatch, tmp_path, trials, video_failure
):
    """Exercise the actual evaluation loop with deterministic simulator/policy doubles."""
    from examples.libero import evaluation_shards

    class Suite:
        n_tasks = 3

        def get_task(self, task_id):
            return types.SimpleNamespace(language=f"task {task_id} " + "long instruction " * 30)

        def get_task_init_states(self, task_id):
            return [task_id * 5 + episode for episode in range(5)]

    observations = []
    video_paths = []
    created_tasks = []

    def save_video(path, *_args, **_kwargs):
        video_paths.append(path)
        if video_failure:
            raise OSError("video encoder failed")

    def make_env(task, *_args):
        created_tasks.append(task.language)
        return Env(), task.language

    class Client:
        def __init__(self, *_args):
            pass

        def get_server_metadata(self):
            return {"consis_model": True, "video_history_frames": 8}

        def infer(self, element):
            observations.append(element)
            return {"actions": np.zeros((5, 7))}

    class Env:
        def seed(self, seed):
            self.current_seed = seed

        def reset(self):
            pass

        def set_init_state(self, state):
            self.state = state
            return {
                "agentview_image": np.full((8, 8, 3), state, dtype=np.uint8),
                "robot0_eye_in_hand_image": np.full((8, 8, 3), state, dtype=np.uint8),
                "robot0_eef_pos": np.zeros(3),
                "robot0_eef_quat": np.array([0.0, 0.0, 0.0, 1.0]),
                "robot0_gripper_qpos": np.zeros(2),
            }

        def step(self, _action):
            return self.set_init_state(self.state), 0, True, {}

        def close(self):
            pass

    libero = types.ModuleType("libero.libero")
    libero.benchmark = types.SimpleNamespace(get_benchmark_dict=lambda: {"libero_10": Suite})
    libero.get_libero_path = lambda _name: "unused"
    dependencies = {
        "libero": types.ModuleType("libero"),
        "libero.libero": libero,
        "libero.libero.envs": types.SimpleNamespace(OffScreenRenderEnv=Env),
        "imageio": types.SimpleNamespace(mimwrite=save_video),
        "openpi_client": types.ModuleType("openpi_client"),
        "openpi_client.image_tools": types.SimpleNamespace(
            convert_to_uint8=lambda image: image, resize_with_pad=lambda image, *_args: image
        ),
        "openpi_client.websocket_client_policy": types.SimpleNamespace(WebsocketClientPolicy=Client),
        "tqdm": types.SimpleNamespace(tqdm=lambda sequence: sequence),
        "tyro": types.ModuleType("tyro"),
        "evaluation_shards": evaluation_shards,
    }
    for name, dependency in dependencies.items():
        monkeypatch.setitem(sys.modules, name, dependency)
    spec = importlib.util.spec_from_file_location("sharded_libero_eval", pathlib.Path(__file__).with_name("main.py"))
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, spec.name, module)
    spec.loader.exec_module(module)
    monkeypatch.setattr(module, "_get_libero_env", make_env)

    paths = []
    for num_shards in [1, 8]:
        for shard_id in range(num_shards):
            result_path = tmp_path / f"{num_shards}_{shard_id}.json"
            module.eval_libero(
                module.Args(
                    task_suite_name="libero_10",
                    num_trials_per_task=trials,
                    num_steps_wait=0,
                    num_shards=num_shards,
                    shard_id=shard_id,
                    results_path=str(result_path),
                    video_out_path=str(tmp_path / f"videos_{num_shards}" / str(shard_id)),
                    require_consis_model=True,
                )
            )
            if num_shards == 8:
                paths.append(result_path)
    sequential = json.loads((tmp_path / "1_0.json").read_text())
    parallel = merge_results(paths, tmp_path / "summary.json")
    assert parallel["episodes"] == sequential["episodes"]
    assert len(video_paths) == len(set(video_paths)) == 2 * Suite.n_tasks * trials
    assert all(len(path.name.encode()) < 100 for path in video_paths)
    for element in observations:
        history = element["observation/video_history"]
        assert history.shape == (8, 8, 8, 3)
        np.testing.assert_array_equal(history[0], element["observation/image"])
        np.testing.assert_array_equal(history[0], history[-1])
        assert element["reset_video_history"]

    # Simulate a stopped run with one complete task, including a saved failure.
    resume_path = tmp_path / "resume.json"
    metadata = {key: value for key, value in sequential.items() if key not in ("episodes",)}
    saved = [dict(record) for record in sequential["episodes"][:trials]]
    saved[0].update(success=False, error="original failure")
    write_results(resume_path, metadata, saved)
    observations.clear()
    created_tasks.clear()
    args = module.Args(
        task_suite_name="libero_10",
        num_trials_per_task=trials,
        num_steps_wait=0,
        results_path=str(resume_path),
        video_out_path=str(tmp_path / "resume_videos"),
        require_consis_model=True,
        resume=True,
    )
    module.eval_libero(args)
    resumed = json.loads(resume_path.read_text())
    assert resumed["episodes"] == saved + sequential["episodes"][trials:]
    assert resumed["total_successes"] == 3 * trials - 1
    assert resumed["total_errors"] == 1
    assert len(observations) == 2 * trials
    assert created_tasks == [Suite().get_task(task_id).language for task_id in (1, 2)]

    # A second resume of a completed shard must not create a simulator or rewrite results.
    original = resume_path.read_bytes()
    observations.clear()
    created_tasks.clear()
    module.eval_libero(args)
    assert observations == []
    assert created_tasks == []
    assert resume_path.read_bytes() == original
