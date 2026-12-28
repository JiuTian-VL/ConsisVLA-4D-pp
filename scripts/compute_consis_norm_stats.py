"""Compute native Consis stats from parquet, without RGB decoding/teachers."""

from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import tqdm
import tyro

from openpi.policies.consis_policy import simulator_actions
from openpi.shared import normalize
from openpi.training import config as config_module


def main(config_name: str = "pi05_libero_consis"):
    config = config_module.get_config(config_name)
    if not getattr(config.model, "use_consis", False):
        raise ValueError("Expected a Consis configuration.")
    states, actions = normalize.RunningStats(), normalize.RunningStats()
    repos = config.data.repo_ids or (config.data.repo_id,)
    frames = 0
    for repo in repos:
        files = sorted((Path(repo) / "data").rglob("*.parquet"))
        if not files:
            raise FileNotFoundError(f"No parquet files under {repo}/data")
        for file in tqdm.tqdm(files, desc=Path(repo).name):
            table = pq.read_table(file, columns=["state", "actions"]).to_pydict()
            states.update(np.asarray(table["state"], dtype=np.float32))
            dataset_actions = np.asarray(table["actions"], dtype=np.float32)
            if config.data.gripper_is_binary:
                dataset_actions = simulator_actions(dataset_actions, one_is_open=config.data.gripper_one_is_open)
            actions.update(dataset_actions)
            frames += len(table["actions"])
    output = config.assets_dirs / config.data.assets.asset_id
    normalize.save(output, {"state": states.get_statistics(), "actions": actions.get_statistics()})
    print(f"Saved stats from {frames} frames to {output}")


if __name__ == "__main__":
    tyro.cli(main)
