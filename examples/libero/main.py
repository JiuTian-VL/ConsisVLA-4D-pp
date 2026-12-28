import collections
import dataclasses
import inspect
import logging
import math
import pathlib
from unittest import mock

from evaluation_shards import episode_indices
from evaluation_shards import load_resume_results
from evaluation_shards import write_results
import imageio
from libero.libero import benchmark
from libero.libero import get_libero_path
from libero.libero.envs import OffScreenRenderEnv
import numpy as np
from openpi_client import image_tools
from openpi_client import websocket_client_policy as _websocket_client_policy
import torch
import tqdm
import tyro

LIBERO_DUMMY_ACTION = [0.0] * 6 + [-1.0]
LIBERO_ENV_RESOLUTION = 256  # resolution used to render training data
CONSIS_VIDEO_HISTORY_FRAMES = 8


@dataclasses.dataclass
class Args:
    #################################################################################################################
    # Model server parameters
    #################################################################################################################
    host: str = "0.0.0.0"
    port: int = 8000
    resize_size: int = 224
    replan_steps: int = 5
    require_consis_model: bool = False

    #################################################################################################################
    # LIBERO environment-specific parameters
    #################################################################################################################
    task_suite_name: str = (
        "libero_spatial"  # Task suite. Options: libero_spatial, libero_object, libero_goal, libero_10, libero_90
    )
    num_steps_wait: int = 10  # Number of steps to wait for objects to stabilize i n sim
    num_trials_per_task: int = 50  # Total rollouts per task across all shards
    num_shards: int = 1
    shard_id: int = 0  # Zero-based; global_episode_id % num_shards
    results_path: str = ""  # Optional JSON results, updated after every episode
    resume: bool = False  # Keep saved results and run only missing global episode IDs.

    #################################################################################################################
    # Utils
    #################################################################################################################
    video_out_path: str = "data/libero/videos"  # Path to save videos

    seed: int = 7  # Random Seed (for reproducibility)


def eval_libero(args: Args) -> None:
    # Validate before connecting to a server or creating an environment.
    episode_indices(0, args.num_trials_per_task, args.num_shards, args.shard_id)
    # Set random seed
    np.random.seed(args.seed)

    # Initialize LIBERO task suite
    benchmark_dict = benchmark.get_benchmark_dict()
    task_suite = benchmark_dict[args.task_suite_name]()
    num_tasks_in_suite = task_suite.n_tasks
    logging.info(f"Task suite: {args.task_suite_name}")
    result_metadata = {
        "task_suite_name": args.task_suite_name,
        "seed": args.seed,
        "num_tasks": num_tasks_in_suite,
        "num_trials_per_task": args.num_trials_per_task,
        "num_shards": args.num_shards,
        "shard_id": args.shard_id,
    }
    episode_results = load_resume_results(args.results_path, result_metadata) if args.resume else []
    completed_ids = {record["global_episode_id"] for record in episode_results}
    if not args.resume:
        write_results(args.results_path, result_metadata, episode_results)
    assigned_episodes = sum(
        task_id * args.num_trials_per_task + episode_idx not in completed_ids
        for task_id in range(num_tasks_in_suite)
        for episode_idx in episode_indices(task_id, args.num_trials_per_task, args.num_shards, args.shard_id)
    )
    logging.info("Keeping %s saved episode results; %s episodes remain.", len(episode_results), assigned_episodes)
    if assigned_episodes == 0:
        return
    logging.info(
        "Shard %s/%s: %s of %s episodes (global IDs are zero-based).",
        args.shard_id,
        args.num_shards,
        assigned_episodes,
        num_tasks_in_suite * args.num_trials_per_task,
    )

    pathlib.Path(args.video_out_path).mkdir(parents=True, exist_ok=True)

    if args.task_suite_name == "libero_spatial":
        max_steps = 220  # longest training demo has 193 steps
    elif args.task_suite_name == "libero_object":
        max_steps = 280  # longest training demo has 254 steps
    elif args.task_suite_name == "libero_goal":
        max_steps = 300  # longest training demo has 270 steps
    elif args.task_suite_name == "libero_10":
        max_steps = 520  # longest training demo has 505 steps
    elif args.task_suite_name == "libero_90":
        max_steps = 400  # longest training demo has 373 steps
    else:
        raise ValueError(f"Unknown task suite: {args.task_suite_name}")

    client = _websocket_client_policy.WebsocketClientPolicy(args.host, args.port)
    server_metadata = client.get_server_metadata()
    if args.require_consis_model and not server_metadata.get("consis_model", False):
        raise ValueError("This evaluation requires a Consis checkpoint server.")
    history_frames = int(server_metadata.get("video_history_frames", CONSIS_VIDEO_HISTORY_FRAMES))
    if history_frames < 1:
        raise ValueError("Server video_history_frames must be positive.")
    logging.info("Collecting %s history frames at every environment step.", history_frames)

    # Start evaluation
    total_episodes = len(episode_results)
    total_successes = sum(record["success"] for record in episode_results)
    for task_id in tqdm.tqdm(range(num_tasks_in_suite)):
        selected_episodes = [
            episode_idx
            for episode_idx in episode_indices(task_id, args.num_trials_per_task, args.num_shards, args.shard_id)
            if task_id * args.num_trials_per_task + episode_idx not in completed_ids
        ]
        if not selected_episodes:
            continue
        # Get task
        task = task_suite.get_task(task_id)

        # Get default LIBERO initial states
        initial_states = _load_initial_states(task_suite, task_id)
        if args.num_trials_per_task > len(initial_states):
            raise ValueError("num_trials_per_task exceeds the available LIBERO initial states.")

        # Initialize LIBERO environment and task description
        env, task_description = _get_libero_env(task, LIBERO_ENV_RESOLUTION, args.seed)

        # Start episodes
        task_episodes, task_successes = 0, 0
        for episode_idx in tqdm.tqdm(selected_episodes):
            global_episode_id = task_id * args.num_trials_per_task + episode_idx
            # Reset simulator RNG independently of worker count and skipped episodes.
            episode_seed = args.seed
            np.random.seed(episode_seed)
            env.seed(episode_seed)
            done = False
            episode_error = None
            logging.info(f"\nTask: {task_description}")

            # Reset environment
            env.reset()
            action_plan = collections.deque()

            # Set initial states
            obs = env.set_init_state(initial_states[episode_idx])

            # Setup
            t = 0
            policy_step = 0
            replay_images = []
            video_history = collections.deque(maxlen=history_frames)
            wrist_video_history = collections.deque(maxlen=history_frames)

            logging.info(
                "Starting global episode %s/%s (task=%s, initial_state=%s, shard=%s)...",
                global_episode_id + 1,
                num_tasks_in_suite * args.num_trials_per_task,
                task_id,
                episode_idx,
                args.shard_id,
            )
            while t < max_steps + args.num_steps_wait:
                try:
                    # IMPORTANT: Do nothing for the first few timesteps because the simulator drops objects
                    # and we need to wait for them to fall
                    if t < args.num_steps_wait:
                        obs, reward, done, info = env.step(LIBERO_DUMMY_ACTION)
                        t += 1
                        continue

                    # Get preprocessed image
                    # IMPORTANT: rotate 180 degrees to match train preprocessing
                    raw_img = np.ascontiguousarray(obs["agentview_image"][::-1, ::-1])
                    raw_wrist_img = np.ascontiguousarray(obs["robot0_eye_in_hand_image"][::-1, ::-1])
                    video_history.append(raw_img)
                    wrist_video_history.append(raw_wrist_img)
                    img = raw_img
                    wrist_img = raw_wrist_img
                    img = image_tools.convert_to_uint8(
                        image_tools.resize_with_pad(img, args.resize_size, args.resize_size)
                    )
                    wrist_img = image_tools.convert_to_uint8(
                        image_tools.resize_with_pad(wrist_img, args.resize_size, args.resize_size)
                    )

                    # Save preprocessed image for replay video
                    replay_images.append(img)

                    if not action_plan:
                        # Finished executing previous action chunk -- compute new chunk
                        # Prepare observations dict
                        element = {
                            "observation/image": img,
                            "observation/wrist_image": wrist_img,
                            "observation/video_history": _history_clip(video_history, history_frames),
                            "observation/wrist_video_history": _history_clip(wrist_video_history, history_frames),
                            "observation/state": np.concatenate(
                                (
                                    obs["robot0_eef_pos"],
                                    _quat2axisangle(obs["robot0_eef_quat"]),
                                    obs["robot0_gripper_qpos"],
                                )
                            ),
                            "prompt": str(task_description),
                            "episode_step": np.asarray(policy_step, dtype=np.int64),
                            "reset_video_history": np.asarray(policy_step == 0),
                        }

                        # Query model to get action
                        action_chunk = client.infer(element)["actions"]
                        assert len(action_chunk) >= args.replan_steps, (
                            f"We want to replan every {args.replan_steps} steps, but policy only predicts {len(action_chunk)} steps."
                        )
                        action_plan.extend(action_chunk[: args.replan_steps])

                    action = action_plan.popleft()

                    # Execute action in environment
                    obs, reward, done, info = env.step(action.tolist())
                    if done:
                        task_successes += 1
                        total_successes += 1
                        break
                    t += 1
                    policy_step += 1

                except Exception as e:
                    episode_error = str(e)
                    logging.exception("Episode failed")
                    break

            task_episodes += 1
            total_episodes += 1

            episode_results.append(
                {
                    "global_episode_id": global_episode_id,
                    "task_id": task_id,
                    "episode_idx": episode_idx,
                    "seed": episode_seed,
                    "success": bool(done),
                    "error": episode_error,
                }
            )
            write_results(args.results_path, result_metadata, episode_results)

            # Save a replay video of the episode
            suffix = "success" if done else "failure"
            if replay_images:
                # Long Plus language instructions exceed the filesystem filename limit.
                video_path = (
                    pathlib.Path(args.video_out_path)
                    / f"rollout_task{task_id:04d}_episode{episode_idx:03d}_{suffix}.mp4"
                )
                try:
                    imageio.mimwrite(video_path, [np.asarray(x) for x in replay_images], fps=10)
                except Exception:
                    logging.exception("Could not save replay %s; episode result is already saved.", video_path)

            # Log current results
            logging.info(f"Success: {done}")
            logging.info(f"# episodes completed so far: {total_episodes}")
            logging.info(f"# successes: {total_successes} ({total_successes / total_episodes * 100:.1f}%)")

        env.close()

        # Log final results
        logging.info(f"Current task success rate: {float(task_successes) / float(task_episodes)}")
        logging.info(f"Current total success rate: {float(total_successes) / float(total_episodes)}")

    logging.info("Total success rate: %s", total_successes / total_episodes if total_episodes else None)
    logging.info(f"Total episodes: {total_episodes}")


def _load_initial_states(task_suite, task_id):
    """Keep the installed benchmark's state selection compatible with PyTorch 1.11."""
    if "weights_only" in inspect.signature(torch.load).parameters:
        return task_suite.get_task_init_states(task_id)
    original_load = torch.load

    def legacy_load(*args, **kwargs):
        if kwargs.pop("weights_only", False):
            raise ValueError("weights_only=True requires a newer simulator PyTorch version.")
        return original_load(*args, **kwargs)

    with mock.patch.object(torch, "load", legacy_load):
        return task_suite.get_task_init_states(task_id)


def _get_libero_env(task, resolution, seed):
    """Initializes and returns the LIBERO environment, along with the task description."""
    task_description = task.language
    task_bddl_file = pathlib.Path(get_libero_path("bddl_files")) / task.problem_folder / task.bddl_file
    env_args = {"bddl_file_name": str(task_bddl_file), "camera_heights": resolution, "camera_widths": resolution}
    env = OffScreenRenderEnv(**env_args)
    env.seed(seed)  # IMPORTANT: seed seems to affect object positions even when using fixed initial state
    return env, task_description


def _history_clip(history: collections.deque, num_frames: int = CONSIS_VIDEO_HISTORY_FRAMES) -> np.ndarray:
    if not history:
        raise ValueError("Cannot build video history from an empty buffer.")
    frames = list(history)
    if len(frames) < num_frames:
        frames = frames + [frames[-1]] * (num_frames - len(frames))
    return np.stack(frames[-num_frames:], axis=0)


def _quat2axisangle(quat):
    """
    Copied from robosuite: https://github.com/ARISE-Initiative/robosuite/blob/eafb81f54ffc104f905ee48a16bb15f059176ad3/robosuite/utils/transform_utils.py#L490C1-L512C55
    """
    # clip quaternion
    if quat[3] > 1.0:
        quat[3] = 1.0
    elif quat[3] < -1.0:
        quat[3] = -1.0

    den = np.sqrt(1.0 - quat[3] * quat[3])
    if math.isclose(den, 0.0):
        # This is (close to) a zero degree rotation, immediately return
        return np.zeros(3)

    return (quat[:3] * 2.0 * math.acos(quat[3])) / den


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    tyro.cli(eval_libero)
