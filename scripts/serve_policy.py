import dataclasses
import enum
import logging
import os
import pathlib
import socket

import tyro

from openpi.policies import policy as _policy
from openpi.policies import policy_config as _policy_config
from openpi.serving import websocket_policy_server
from openpi.shared import normalize as _normalize
from openpi.training import config as _config


class EnvMode(enum.Enum):
    """Supported environments."""

    ALOHA = "aloha"
    ALOHA_SIM = "aloha_sim"
    DROID = "droid"
    LIBERO = "libero"
    ROBOTWIN = "robotwin"


@dataclasses.dataclass
class Checkpoint:
    """Load a policy from a trained checkpoint."""

    # Training config name (e.g., "pi0_aloha_sim").
    config: str
    # Checkpoint directory (e.g., "checkpoints/pi0_aloha_sim/exp/10000").
    dir: str


@dataclasses.dataclass
class Default:
    """Use the default policy for the given environment."""


@dataclasses.dataclass
class Args:
    """Arguments for the serve_policy script."""

    # Environment to serve the policy for. This is only used when serving default policies.
    env: EnvMode = EnvMode.ALOHA_SIM

    # If provided, will be used in case the "prompt" key is not present in the data, or if the model doesn't have a default
    # prompt.
    default_prompt: str | None = None

    # Port to serve the policy on.
    port: int = 8000
    # Record the policy's behavior for debugging.
    record: bool = False

    # Specifies how to load the policy. If not provided, the default policy for the environment will be used.
    policy: Checkpoint | Default = dataclasses.field(default_factory=Default)


# Default checkpoints that should be used for each environment.
DEFAULT_CHECKPOINT: dict[EnvMode, Checkpoint] = {
    EnvMode.ALOHA: Checkpoint(
        config="pi05_aloha",
        dir="gs://openpi-assets/checkpoints/pi05_base",
    ),
    EnvMode.ALOHA_SIM: Checkpoint(
        config="pi0_aloha_sim",
        dir="gs://openpi-assets/checkpoints/pi0_aloha_sim",
    ),
    EnvMode.DROID: Checkpoint(
        config="pi05_droid",
        dir="gs://openpi-assets/checkpoints/pi05_droid",
    ),
    EnvMode.LIBERO: Checkpoint(
        config="pi05_libero",
        dir="gs://openpi-assets/checkpoints/pi05_libero",
    ),
}


def create_default_policy(env: EnvMode, *, default_prompt: str | None = None) -> _policy.Policy:
    """Create a default policy for the given environment."""
    if checkpoint := DEFAULT_CHECKPOINT.get(env):
        return _policy_config.create_trained_policy(
            _config.get_config(checkpoint.config), checkpoint.dir, default_prompt=default_prompt
        )
    raise ValueError(f"Unsupported environment mode: {env}")


def _patch_model_config_from_checkpoint_metadata(
    train_config: _config.TrainConfig,
    checkpoint_dir: str,
) -> _config.TrainConfig:
    from openpi.shared.consis_paths import checkpoint_metadata_path
    from openpi.shared.consis_paths import read_checkpoint_metadata

    try:
        metadata_path = checkpoint_metadata_path(checkpoint_dir)
    except FileNotFoundError:
        return train_config
    try:
        metadata = read_checkpoint_metadata(checkpoint_dir)
    except Exception:
        logging.exception("Failed to load checkpoint metadata from %s", metadata_path)
        return train_config

    model_config_dict = metadata.get("config", {}).get("model", {})
    if not isinstance(model_config_dict, dict):
        return train_config

    model_cfg = train_config.model
    valid_model_fields = {field.name for field in dataclasses.fields(model_cfg)}
    model_updates = {key: value for key, value in model_config_dict.items() if key in valid_model_fields}
    if not model_updates:
        return train_config

    logging.info("Loading model config overrides from %s", metadata_path)
    return dataclasses.replace(train_config, model=dataclasses.replace(model_cfg, **model_updates))


def _patch_consis_config_from_env(train_config: _config.TrainConfig) -> _config.TrainConfig:
    model_cfg = train_config.model
    if not bool(getattr(model_cfg, "use_consis", False)):
        return train_config

    model_updates = {}
    if not getattr(model_cfg, "consis_vggt_weight_path", None):
        vggt_weight_path = os.environ.get("CONSIS_VGGT_CKPT")
        if vggt_weight_path:
            model_updates["consis_vggt_weight_path"] = vggt_weight_path

    video_encoder_cfg = os.environ.get("CONSIS_VIDEO_ENCODER_CFG")
    if video_encoder_cfg:
        model_updates["consis_video_encoder_cfg"] = video_encoder_cfg

    train_updates = {}
    if model_updates:
        train_updates["model"] = dataclasses.replace(model_cfg, **model_updates)

    data_cfg = train_config.data
    data_updates = {}
    asset_id = os.environ.get("CONSIS_ASSET_ID")
    assets_dir = os.environ.get("CONSIS_ASSETS_DIR")
    if asset_id or assets_dir:
        data_updates["assets"] = dataclasses.replace(
            data_cfg.assets,
            asset_id=asset_id or data_cfg.assets.asset_id,
            assets_dir=assets_dir or data_cfg.assets.assets_dir,
        )

    repo_id = os.environ.get("CONSIS_REPO_ID")
    if repo_id:
        data_updates["repo_id"] = repo_id
        data_updates["repo_ids"] = ()

    repo_ids = os.environ.get("CONSIS_REPO_IDS")
    if repo_ids:
        data_updates["repo_ids"] = tuple(item for item in repo_ids.split(",") if item)

    if data_updates:
        train_updates["data"] = dataclasses.replace(data_cfg, **data_updates)

    if not train_updates:
        return train_config
    return dataclasses.replace(train_config, **train_updates)


def _load_norm_stats_from_env() -> dict | None:
    norm_stats_dir = os.environ.get("CONSIS_NORM_STATS_DIR")
    if not norm_stats_dir:
        return None

    path = pathlib.Path(norm_stats_dir)
    if path.name == "norm_stats.json":
        path = path.parent
    logging.info("Loading Consis norm stats from %s", path)
    return _normalize.load(path)


def create_policy(args: Args) -> _policy.Policy:
    """Create a policy from the given arguments."""
    match args.policy:
        case Checkpoint():
            train_config = _config.get_config(args.policy.config)
            consis = bool(getattr(train_config.model, "use_consis", False))
            if not consis:
                train_config = _patch_model_config_from_checkpoint_metadata(train_config, args.policy.dir)
            train_config = _patch_consis_config_from_env(train_config)
            norm_stats = None if consis else _load_norm_stats_from_env()
            return _policy_config.create_trained_policy(
                train_config,
                args.policy.dir,
                default_prompt=args.default_prompt,
                norm_stats=norm_stats,
            )
        case Default():
            return create_default_policy(args.env, default_prompt=args.default_prompt)


def main(args: Args) -> None:
    policy = create_policy(args)
    policy_metadata = policy.metadata

    # Record the policy's behavior.
    if args.record:
        policy = _policy.PolicyRecorder(policy, "policy_records")

    hostname = socket.gethostname()
    local_ip = socket.gethostbyname(hostname)
    logging.info("Creating server (host: %s, ip: %s)", hostname, local_ip)

    server = websocket_policy_server.WebsocketPolicyServer(
        policy=policy,
        host="0.0.0.0",
        port=args.port,
        metadata=policy_metadata,
    )
    server.serve_forever()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, force=True)
    main(tyro.cli(Args))
