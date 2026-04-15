#!/bin/bash
set -euo pipefail

policy_name=evo1_ws
task_name=${1}
task_config=${2}
ckpt_setting=${3:-step_55000}
seed=${4:-0}
gpu_id=${5:-0}
ws_uri=${6:-ws://127.0.0.1:9000}
action_chunk_exec=${7:-10}

export CUDA_VISIBLE_DEVICES=${gpu_id}
echo -e "\033[33mgpu id (to use): ${gpu_id}\033[0m"

cd ../..

PYTHONWARNINGS=ignore::UserWarning \
python script/eval_policy.py --config policy/${policy_name}/deploy_policy.yml \
  --overrides \
  --task_name ${task_name} \
  --task_config ${task_config} \
  --ckpt_setting ${ckpt_setting} \
  --seed ${seed} \
  --policy_name ${policy_name} \
  --ws_uri ${ws_uri} \
  --action_chunk_exec ${action_chunk_exec}
