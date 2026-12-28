#!/usr/bin/env bash
# Source after changing to the repository root. Never start a job from this file.
export USE_TF="${USE_TF:-0}"
export TRANSFORMERS_NO_TF="${TRANSFORMERS_NO_TF:-1}"
export JAX_PLATFORMS="${JAX_PLATFORMS:-cpu}"
export PYTHONPATH="$PWD/src:$PWD/packages/openpi-client/src:${PYTHONPATH:-}"
if [[ -f "$PWD/.env.local" ]]; then
    # Optional machine-specific paths; never included in source releases.
    source "$PWD/.env.local"
fi
