#!/usr/bin/env bash
set -euo pipefail

usage() {
  cat <<'EOF'
Usage: ./benchmark_megatron <config_name[.toml]> [OPTIONS]

Examples:
  ./benchmark_megatron llama_70b
  ./benchmark_megatron llama_70b.toml --dry-run
  ./benchmark_megatron llama_70b --skip-iters 2

Options:
  --dry-run              Print the resolved command without executing training
  --skip-iters N         Skip the first N iterations when computing average
                         throughput (overrides training.skip_iters in TOML)
  --nsys-profile         Wrap torchrun with nsys profile
                         (overrides profiling.nsys_profile in TOML)
  --nsys-output PATH     nsys output path; %q{LOCAL_RANK} expands per-rank
                         (overrides profiling.nsys_output in TOML)

Notes:
  - Run this after entering the container via setup.sh.
  - Config is resolved as /workspace/megatron/configs/<config_name>.toml.
  - GPU count comes from distributed.gpus_per_node in the TOML.
  - skip_iters can also be set in the TOML under [training].
  - For scoped nsys capture, also set training.profile = true with
    profile_step_start / profile_step_end in the TOML.
EOF
}

if [[ $# -lt 1 ]]; then
  usage
  exit 1
fi

CONFIG_NAME="$1"
if [[ "$CONFIG_NAME" != *.toml ]]; then
  CONFIG_NAME="${CONFIG_NAME}.toml"
fi

CONFIG_PATH="/workspace/megatron/configs/$CONFIG_NAME"

if [[ ! -f "$CONFIG_PATH" ]]; then
  echo "Config file not found: $CONFIG_PATH"
  exit 1
fi

python3 /workspace/megatron/run_megatron.py \
  --config "$CONFIG_PATH" \
  --megatron-root /opt/Megatron-LM \
  "${@:2}"
