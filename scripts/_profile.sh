# shellcheck shell=bash
# Shared preamble for the entry scripts: runtime interpreter, argument merging,
# and loaders for model profiles and the shared deployment. Sourced, never executed.

export PYTHONDONTWRITEBYTECODE=1

fail() {
    printf '%s: %s\n' "${0##*/}" "$*" >&2
    exit 1
}

SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[1]}")" && pwd)
REPO_ROOT=$(cd -- "$SCRIPT_DIR/.." && pwd)
PROFILES_DIR="$REPO_ROOT/config/profiles"
DEPLOYMENTS_DIR="$REPO_ROOT/config/deployments"

# shellcheck disable=SC2034
VLLM_PYTHON="$REPO_ROOT/.venv/bin/python"

valid_name() {
    [[ "$1" =~ ^[a-z0-9][a-z0-9._-]*$ ]]
}

positive_integer() {
    [[ "$1" =~ ^[1-9][0-9]*$ ]]
}

option_key() {
    local raw=${1%%=*} prefix rest=""
    if [[ "$raw" == *.* ]]; then
        prefix=${raw%%.*}
        rest=.${raw#*.}
    else
        prefix=$raw
    fi
    printf '%s%s\n' "${prefix//_/-}" "$rest"
}

# Engine options owned by the launcher itself. Neither VLLM_ARGS nor --extra-arg
# may restate them, and VLLM_API_KEY never enters argv because /proc/<pid>/cmdline
# is world-readable on a shared host.
refuse_launcher_options() {  # <where> <engine-arg>...
    local where=$1 token name
    shift
    for token in "$@"; do
        name=$(option_key "$token")
        case $name in
            --model | --served-model-name | --host | --port | --api-key | \
            --runner | --convert | --tensor-parallel-size | -tp | \
            --max-model-len | --gpu-memory-utilization)
                fail "$where must not set $name: the launcher sets it" ;;
        esac
    done
}

# Merge profile VLLM_ARGS with --extra-arg overrides, dropping earlier groups
# whose option key is overridden later so vLLM emits no duplicate-key warnings.
merge_engine_args() {
    ENGINE_ARGS=()
    (($# > 0)) || return 0
    local tokens=("$@") keys=() starts=() lengths=()
    local i=0 n=$# j key len superseded
    while ((i < n)); do
        if [[ "${tokens[i]}" =~ ^--?[A-Za-z] ]]; then
            key=$(option_key "${tokens[i]}")
            starts+=("$i")
            keys+=("$key")
            len=1
            if [[ "${tokens[i]}" != *=* ]]; then
                while ((i + len < n)) && [[ ! "${tokens[i + len]}" =~ ^--?[A-Za-z] ]]; do
                    ((len += 1))
                done
            fi
            lengths+=("$len")
            ((i += len))
        else
            starts+=("$i")
            keys+=("")
            lengths+=("1")
            ((i += 1))
        fi
    done
    for ((i = 0; i < ${#keys[@]}; i++)); do
        superseded=0
        if [[ -n "${keys[i]}" ]]; then
            for ((j = i + 1; j < ${#keys[@]}; j++)); do
                if [[ "${keys[j]}" == "${keys[i]}" ]]; then
                    superseded=1
                    break
                fi
            done
        fi
        if ((superseded == 0)); then
            ENGINE_ARGS+=("${tokens[@]:starts[i]:lengths[i]}")
        fi
    done
}

load_profile() {
    local name=$1 key declaration
    valid_name "$name" || fail "profile name is empty or invalid: $name"
    PROFILE="$PROFILES_DIR/$name.conf"
    [[ -r "$PROFILE" ]] || fail "profile is not readable: $PROFILE"

    unset VLLM_MODEL_PATH VLLM_SERVED_MODEL_NAME VLLM_TASK \
          VLLM_TENSOR_PARALLEL_SIZE VLLM_MAX_MODEL_LEN \
          VLLM_RELEASE_DATE VLLM_KNOWLEDGE_CUTOFF VLLM_NOTE VLLM_ARGS
    # shellcheck source=/dev/null
    source "$PROFILE"

    for key in VLLM_MODEL_PATH VLLM_SERVED_MODEL_NAME VLLM_TASK \
               VLLM_TENSOR_PARALLEL_SIZE VLLM_MAX_MODEL_LEN \
               VLLM_RELEASE_DATE VLLM_NOTE; do
        [[ -n "${!key:-}" ]] || fail "$key is required in $PROFILE"
    done
    [[ -d "$VLLM_MODEL_PATH" ]] || fail "VLLM_MODEL_PATH is not a directory: $VLLM_MODEL_PATH"
    [[ "$VLLM_TASK" == generate || "$VLLM_TASK" == embed ]] || \
        fail "VLLM_TASK must be generate or embed in $PROFILE, got: $VLLM_TASK"
    positive_integer "$VLLM_TENSOR_PARALLEL_SIZE" || \
        fail "VLLM_TENSOR_PARALLEL_SIZE must be a positive integer in $PROFILE"
    positive_integer "$VLLM_MAX_MODEL_LEN" || \
        fail "VLLM_MAX_MODEL_LEN must be a positive integer in $PROFILE"
    declaration=$(declare -p VLLM_ARGS 2>/dev/null) || fail "VLLM_ARGS is required in $PROFILE"
    [[ "$declaration" == "declare -a "* ]] || fail "VLLM_ARGS must be a Bash array in $PROFILE"
    refuse_launcher_options "VLLM_ARGS in $PROFILE" "${VLLM_ARGS[@]}"
}

load_deployment() {
    local selector="$DEPLOYMENTS_DIR/active" id
    if [[ -n "${VLLM_DEPLOYMENT:-}" ]]; then
        id=$VLLM_DEPLOYMENT
    else
        [[ -r "$selector" ]] || fail "active deployment selector is not readable: $selector"
        id=$(<"$selector")
    fi
    valid_name "$id" || fail "active deployment ID is empty or invalid: $id"
    DEPLOYMENT="$DEPLOYMENTS_DIR/$id.conf"
    [[ -r "$DEPLOYMENT" ]] || fail "deployment is not readable: $DEPLOYMENT"

    unset VLLM_PROFILE VLLM_PORT VLLM_GPUS VLLM_CPU_CORES VLLM_CPU_AFFINITY \
          VLLM_NUMA_NODES VLLM_LAUNCH_ARGS
    # shellcheck source=/dev/null
    source "$DEPLOYMENT"

    positive_integer "${VLLM_PORT:-}" && ((VLLM_PORT < 65535)) || \
        fail "VLLM_PORT must be a TCP port below 65535 in $DEPLOYMENT, got: ${VLLM_PORT:-}"
}
