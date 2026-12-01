#!/usr/bin/env bash
set -eo pipefail
project=/mnt/afs/260010023/projects/rl-final-progress
if [[ ! -r "$project/scripts/course_env.sh" ]]; then
    echo "Missing course project on shared AFS: $project" >&2
    exit 1
fi
source "$project/scripts/course_env.sh"
set -u
here=$(cd "$(dirname "$0")" && pwd -P)
cache=${TMPDIR:-/tmp}/course-reward-cache-$(id -u)
mkdir -p "$cache"
export VLLM_CACHE_ROOT=${VLLM_CACHE_ROOT:-$cache/vllm}
export TRITON_CACHE_DIR=${TRITON_CACHE_DIR:-$cache/triton}
export PYTHONUNBUFFERED=1
exec "$SMOKE_PYTHON" "$here/experiment.py" "$@"
