#!/usr/bin/env bash
set -euo pipefail

if [[ $# -ne 2 ]]; then
    echo "Usage: $0 TT_METAL_SOURCE NEW_BUILD_CHECKOUT" >&2
    exit 2
fi

txnn_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)"
revision=843127cb45b5a96a30e83bd7395b3c3642a0ded7
if [[ -e "$2" || -L "$2" ]]; then
    echo "Build checkout already exists: $2" >&2
    exit 2
fi

git clone --no-checkout -- "$1" "$2"
git -C "$2" sparse-checkout set --no-cone '/*' '!/research/'
git -C "$2" switch --detach "$revision"
ln -s -- "$txnn_root/research" "$2/research"
exclude_file="$(git -C "$2" rev-parse --git-path info/exclude)"
printf '\n/research\n' >> "$2/$exclude_file"
