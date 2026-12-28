#!/usr/bin/env bash
# Download the exact C-JEPA CLEVRER slot encoder used by the released policy.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
source scripts-sh/_common.sh

if [[ "${1:-}" == --help || "${1:-}" == -h ]]; then
    echo "Usage: bash scripts-sh/download_videosaur.sh [destination.ckpt]"
    exit 0
fi
if [[ "$#" -gt 1 ]]; then
    echo "Expected at most one destination argument." >&2
    exit 1
fi

destination="${1:-${CONSIS_VIDEOSAUR_CKPT:-$PWD/assets/teachers/videosaur.ckpt}}"
expected="6eea3d9054f266623d84ab25401d6206e8a26c7971a799def5768d2c6d5e301a"
revision="f7edd9c2948622661bf301dec4b17587fd0e8d8b"
url="https://huggingface.co/HazelNam/CJEPA/resolve/$revision/clevrer_videosaur_model.ckpt"

verify() {
    local actual
    actual="$(sha256sum "$1")"
    if [[ "${actual%% *}" != "$expected" ]]; then
        echo "VideoSAUR SHA-256 differs from the published encoder: $1" >&2
        return 1
    fi
}

if [[ -e "$destination" ]]; then
    verify "$destination"
    echo "Verified existing encoder: $destination"
    exit 0
fi
mkdir -p "$(dirname "$destination")"
temporary="$(mktemp "$destination.download.XXXXXX")"
trap 'rm -f "$temporary"' EXIT
curl --fail --location --retry 3 --output "$temporary" "$url"
verify "$temporary"
mv -n "$temporary" "$destination"
verify "$destination"
echo "Downloaded and verified encoder: $destination"
