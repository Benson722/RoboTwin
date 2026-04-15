#!/usr/bin/env bash
set -euo pipefail

# 修正版：支持 RoboTwin 单臂 embodiment 的正确写法。
#
# 关键区别：
#   aloha-agilex 是双臂平台，可写成：
#       embodiment: [aloha-agilex]
#   ARX-X5 / ur5-wsg 在 RoboTwin 里应按“两个单臂 + 间距”写：
#       embodiment: [ARX-X5, ARX-X5, 0.6]
#       embodiment: [ur5-wsg, ur5-wsg, 0.8]
#
# 用法：
#   bash run_table1_eval_fixed.sh [ckpt_setting] [method_name] [seed] [gpu_id] [mode] [policy_name]
#
# 例子：
#   bash run_table1_eval_fixed.sh step_55000 multi_emb_step55000 0 0 matched evo1_ws
#   bash run_table1_eval_fixed.sh step_55000 multi_emb_step55000 0 0 all3 evo1_ws
#
# mode:
#   matched  -> 主表推荐设置
#   all3     -> 每个 task/setting 都跑 ARX-X5 / aloha-agilex / ur5-wsg
#
# 注意：
#   1) 先 conda activate RoboTwin
#   2) 先启动 Evo-1 websocket server
#   3) 不要并发运行本脚本，因为会临时改写共享 task_config/demo_*.yml

CKPT_SETTING=${1:-step_55000}
METHOD_NAME=${2:-multi_emb_step55000}
SEED=${3:-0}
GPU_ID=${4:-0}
MODE=${5:-matched}
POLICY_NAME=${6:-evo1_ws}

ROBOTWIN_ROOT=${ROBOTWIN_ROOT:-/home/zhangyiqing/RoboTwin}
POLICY_DIR=${POLICY_DIR:-${ROBOTWIN_ROOT}/policy/${POLICY_NAME}}
TASK_CONFIG_DIR=${TASK_CONFIG_DIR:-${ROBOTWIN_ROOT}/task_config}
RESULT_ROOT=${RESULT_ROOT:-${ROBOTWIN_ROOT}/eval_result}
ASSETS_DIR=${ASSETS_DIR:-${ROBOTWIN_ROOT}/assets/embodiments}
UPDATE_PATH_SCRIPT=${UPDATE_PATH_SCRIPT:-${ROBOTWIN_ROOT}/script/update_embodiment_config_path.py}

CLEAN_YML="${TASK_CONFIG_DIR}/demo_clean.yml"
RAND_YML="${TASK_CONFIG_DIR}/demo_randomized.yml"
EVAL_SH="${POLICY_DIR}/eval.sh"

for f in "${CLEAN_YML}" "${RAND_YML}" "${EVAL_SH}"; do
  if [[ ! -f "${f}" ]]; then
    echo "[ERROR] 找不到 ${f}" >&2
    exit 1
  fi
done

alias_to_spec() {
  local alias="$1"
  case "$alias" in
    ARX-X5) echo 'ARX-X5, ARX-X5, 0.6' ;;
    ur5-wsg) echo 'ur5-wsg, ur5-wsg, 0.8' ;;
    aloha-agilex) echo 'aloha-agilex' ;;
    *) echo "[ERROR] 未知 embodiment alias: ${alias}" >&2; exit 1 ;;
  esac
}

check_embodiment_assets() {
  local alias="$1"
  local emb_dir="${ASSETS_DIR}/${alias}"
  if [[ ! -d "${emb_dir}" ]]; then
    echo "[ERROR] 缺少资产目录: ${emb_dir}" >&2
    echo "        请先执行: bash script/_download_assets.sh" >&2
    return 1
  fi

  if [[ ! -f "${emb_dir}/config.yml" ]]; then
    echo "[ERROR] 缺少 ${emb_dir}/config.yml" >&2
    return 1
  fi

  case "$alias" in
    ARX-X5|ur5-wsg)
      if [[ ! -f "${emb_dir}/curobo.yml" ]]; then
        echo "[ERROR] 缺少 ${emb_dir}/curobo.yml" >&2
        if [[ -f "${UPDATE_PATH_SCRIPT}" ]]; then
          echo "        请在 RoboTwin 根目录执行: python script/update_embodiment_config_path.py" >&2
        else
          echo "        你可能还没有运行过 update_embodiment_config_path.py" >&2
        fi
        return 1
      fi
      ;;
    aloha-agilex)
      if [[ ! -f "${emb_dir}/curobo_left.yml" || ! -f "${emb_dir}/curobo_right.yml" ]]; then
        echo "[ERROR] 缺少 ${emb_dir}/curobo_left.yml 或 curobo_right.yml" >&2
        if [[ -f "${UPDATE_PATH_SCRIPT}" ]]; then
          echo "        请在 RoboTwin 根目录执行: python script/update_embodiment_config_path.py" >&2
        fi
        return 1
      fi
      ;;
  esac
}

TIMESTAMP=$(date '+%Y%m%d_%H%M%S')
RUN_DIR="${POLICY_DIR}/batch_eval_results/${METHOD_NAME}_${CKPT_SETTING}_${MODE}_${TIMESTAMP}"
LOG_DIR="${RUN_DIR}/logs"
YAML_SNAPSHOT_DIR="${RUN_DIR}/yaml_snapshots"
mkdir -p "${LOG_DIR}" "${YAML_SNAPSHOT_DIR}"

CLEAN_BAK="${RUN_DIR}/demo_clean.yml.bak"
RAND_BAK="${RUN_DIR}/demo_randomized.yml.bak"
cp "${CLEAN_YML}" "${CLEAN_BAK}"
cp "${RAND_YML}" "${RAND_BAK}"

restore_configs() {
  if [[ -f "${CLEAN_BAK}" ]]; then cp "${CLEAN_BAK}" "${CLEAN_YML}"; fi
  if [[ -f "${RAND_BAK}" ]]; then cp "${RAND_BAK}" "${RAND_YML}"; fi
}
trap restore_configs EXIT INT TERM

TSV_FILE="${RUN_DIR}/results_long.tsv"
cat > "${TSV_FILE}" <<'TSV'
run_timestamp	method_name	ckpt_setting	task	setting	embodiment_alias	embodiment_spec	seed	gpu_id	exit_code	success	total	success_rate_float	success_rate_percent	result_file	log_file
TSV

set_embodiment_spec() {
  local yaml_file="$1"
  local spec="$2"
  python3 - "$yaml_file" "$spec" <<'PY'
import pathlib
import re
import sys

path = pathlib.Path(sys.argv[1])
spec = sys.argv[2]
text = path.read_text(encoding='utf-8')
pattern = re.compile(r'(?m)^embodiment:\s*\[[^\]]*\].*$')
new_line = f'embodiment: [{spec}]'
if pattern.search(text):
    text = pattern.sub(new_line, text, count=1)
else:
    lines = text.splitlines()
    inserted = False
    new_lines = []
    for line in lines:
        new_lines.append(line)
        if line.strip().startswith('save_freq:') and not inserted:
            new_lines.append(new_line)
            inserted = True
    if not inserted:
        new_lines.insert(0, new_line)
    text = '\n'.join(new_lines) + ('\n' if text.endswith('\n') else '')
path.write_text(text, encoding='utf-8')
print(f'[OK] set {path} -> embodiment: [{spec}]')
PY
}

get_latest_result_file() {
  local task="$1"
  local setting="$2"
  local base_dir="${RESULT_ROOT}/${task}/${POLICY_NAME}/${setting}/${CKPT_SETTING}"
  if [[ ! -d "${base_dir}" ]]; then
    return 0
  fi
  find "${base_dir}" -type f -name '_result.txt' -printf '%T@\t%p\n' 2>/dev/null | sort -nr | head -n 1 | cut -f2-
}

parse_result_file() {
  local result_file="$1"
  python3 - "$result_file" <<'PY'
import pathlib
import re
import sys

path = pathlib.Path(sys.argv[1])
if not path.exists():
    print('\t\t\t')
    raise SystemExit(0)

text = path.read_text(encoding='utf-8', errors='ignore').strip()
success = ''
total = ''
float01 = ''
percent = ''

m = re.search(r'Success rate:\s*(\d+)\s*/\s*(\d+)\s*=>\s*([0-9.]+)%', text)
if m:
    success = m.group(1)
    total = m.group(2)
    percent = m.group(3)
    try:
        float01 = f"{int(success)/int(total):.4f}"
    except Exception:
        float01 = ''
else:
    m = re.search(r'(^|\n)\s*([01](?:\.\d+)?)\s*$', text)
    if m:
        float01 = m.group(2)
        try:
            percent = f"{float(float01) * 100:.1f}"
        except Exception:
            percent = ''
    else:
        nums = re.findall(r'([01]\.\d+)', text)
        if nums:
            float01 = nums[-1]
            try:
                percent = f"{float(float01) * 100:.1f}"
            except Exception:
                percent = ''

print(f"{success}\t{total}\t{float01}\t{percent}")
PY
}

append_tsv_row() {
  local run_ts="$1"
  local task="$2"
  local setting="$3"
  local alias="$4"
  local spec="$5"
  local exit_code="$6"
  local success="$7"
  local total="$8"
  local sr_float="$9"
  local sr_percent="${10}"
  local result_file="${11}"
  local log_file="${12}"
  printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n' \
    "$run_ts" "$METHOD_NAME" "$CKPT_SETTING" "$task" "$setting" "$alias" "$spec" "$SEED" "$GPU_ID" \
    "$exit_code" "$success" "$total" "$sr_float" "$sr_percent" "$result_file" "$log_file" >> "${TSV_FILE}"
}

run_one() {
  local task="$1"
  local setting="$2"
  local alias="$3"
  local spec
  spec=$(alias_to_spec "$alias")

  check_embodiment_assets "$alias"

  local yaml_file
  if [[ "$setting" == "demo_clean" ]]; then
    yaml_file="${CLEAN_YML}"
  elif [[ "$setting" == "demo_randomized" ]]; then
    yaml_file="${RAND_YML}"
  else
    echo "[ERROR] 未知 setting: $setting" >&2
    exit 1
  fi

  echo
  echo "============================================================"
  echo "[RUN] task=${task} | setting=${setting} | alias=${alias}"
  echo "[RUN] yaml embodiment spec = [${spec}]"
  echo "============================================================"

  set_embodiment_spec "$yaml_file" "$spec"
  cp "$yaml_file" "${YAML_SNAPSHOT_DIR}/${task}_${setting}_${alias}.yml"

  local run_ts
  run_ts=$(date '+%Y-%m-%d %H:%M:%S')
  local log_file="${LOG_DIR}/${task}__${setting}__${alias}.log"

  pushd "${POLICY_DIR}" >/dev/null
  set +e
  bash "${EVAL_SH}" "$task" "$setting" "$CKPT_SETTING" "$SEED" "$GPU_ID" 2>&1 | tee "$log_file"
  local cmd_status=${PIPESTATUS[0]}
  set -e
  popd >/dev/null

  local result_file
  result_file=$(get_latest_result_file "$task" "$setting" || true)

  local parsed=$'\t\t\t'
  if [[ -n "${result_file}" && -f "${result_file}" ]]; then
    parsed=$(parse_result_file "$result_file")
  fi

  local success total sr_float sr_percent
  success=$(printf '%s' "$parsed" | cut -f1)
  total=$(printf '%s' "$parsed" | cut -f2)
  sr_float=$(printf '%s' "$parsed" | cut -f3)
  sr_percent=$(printf '%s' "$parsed" | cut -f4)

  append_tsv_row "$run_ts" "$task" "$setting" "$alias" "$spec" "$cmd_status" "$success" "$total" "$sr_float" "$sr_percent" "$result_file" "$log_file"

  if [[ "${sr_percent}" =~ ^[0-9]+([.][0-9]+)?$ ]]; then
    echo "[DONE] ${task} | ${setting} | ${alias} -> ${sr_percent}%"
  else
    echo "[DONE] ${task} | ${setting} | ${alias} -> 未解析到结果（请查看 log/result 文件）"
  fi
}

generate_summaries() {
  python3 - "$TSV_FILE" "$RUN_DIR" "$METHOD_NAME" "$MODE" <<'PY'
import csv
import pathlib
import sys

tsv_path = pathlib.Path(sys.argv[1])
run_dir = pathlib.Path(sys.argv[2])
method_name = sys.argv[3]
mode = sys.argv[4]

rows = []
with tsv_path.open('r', encoding='utf-8') as f:
    reader = csv.DictReader(f, delimiter='\t')
    rows = list(reader)

csv_path = run_dir / 'results_long.csv'
with csv_path.open('w', encoding='utf-8', newline='') as f:
    writer = csv.DictWriter(f, fieldnames=rows[0].keys() if rows else [])
    writer.writeheader()
    writer.writerows(rows)

md_path = run_dir / 'results_long.md'
with md_path.open('w', encoding='utf-8') as f:
    f.write(f'# Batch Eval Results: {method_name}\n\n')
    f.write('| Task | Setting | Alias | Embodiment Spec | Success/Total | Success Rate (%) | Exit Code | Result File | Log File |\n')
    f.write('|---|---|---|---|---:|---:|---:|---|---|\n')
    for r in rows:
        st = ''
        if r['success'] and r['total']:
            st = f"{r['success']}/{r['total']}"
        f.write(
            f"| {r['task']} | {r['setting']} | {r['embodiment_alias']} | `{r['embodiment_spec']}` | {st} | {r['success_rate_percent']} | {r['exit_code']} | {r['result_file']} | {r['log_file']} |\n"
        )

# 只为 matched 模式生成“主表一列”
if mode == 'matched':
    want_tasks = [
        ('click_alarmclock', 'demo_clean'),
        ('dump_bin_bigbin', 'demo_clean'),
        ('place_bread_basket', 'demo_clean'),
        ('place_can_basket', 'demo_clean'),
        ('click_alarmclock', 'demo_randomized'),
        ('dump_bin_bigbin', 'demo_randomized'),
        ('place_bread_basket', 'demo_randomized'),
        ('place_can_basket', 'demo_randomized'),
    ]
    idx = {(r['task'], r['setting']): r for r in rows}
    out = run_dir / f'table1_column_{method_name}.md'
    with out.open('w', encoding='utf-8') as f:
        f.write(f'| Task | Eval config | {method_name} |\n')
        f.write('|---|---|---:|\n')
        for task, setting in want_tasks:
            r = idx.get((task, setting))
            value = r['success_rate_percent'] if r else ''
            f.write(f'| {task} | {setting} | {value} |\n')

print(f'[OK] wrote summaries under: {run_dir}')
PY
}

# 预检：如果 update_embodiment_config_path.py 存在，提醒一次
if [[ -f "${UPDATE_PATH_SCRIPT}" ]]; then
  echo "[INFO] RoboTwin 如切过机器或重装过 assets，建议先在根目录执行一次："
  echo "       python script/update_embodiment_config_path.py"
fi

if [[ "$MODE" == "matched" ]]; then
  run_one click_alarmclock demo_clean ARX-X5
  run_one dump_bin_bigbin demo_clean ARX-X5
  run_one place_bread_basket demo_clean ur5-wsg
  run_one place_can_basket demo_clean ur5-wsg

  run_one click_alarmclock demo_randomized ARX-X5
  run_one dump_bin_bigbin demo_randomized ARX-X5
  run_one place_bread_basket demo_randomized ur5-wsg
  run_one place_can_basket demo_randomized ur5-wsg
elif [[ "$MODE" == "all3" ]]; then
  tasks=(click_alarmclock dump_bin_bigbin place_bread_basket place_can_basket)
  settings=(demo_clean demo_randomized)
  aliases=(ARX-X5 aloha-agilex ur5-wsg)
  for task in "${tasks[@]}"; do
    for setting in "${settings[@]}"; do
      for alias in "${aliases[@]}"; do
        run_one "$task" "$setting" "$alias"
      done
    done
  done
else
  echo "[ERROR] mode 只支持 matched / all3，收到: ${MODE}" >&2
  exit 1
fi

generate_summaries

echo
echo "[ALL DONE] 输出目录: ${RUN_DIR}"
echo "[ALL DONE] 重点文件:"
echo "  - ${RUN_DIR}/results_long.csv"
echo "  - ${RUN_DIR}/results_long.md"
if [[ "$MODE" == "matched" ]]; then
  echo "  - ${RUN_DIR}/table1_column_${METHOD_NAME}.md"
fi
