#!/usr/bin/env bash
# 在挂载个人 AFS 目录的 CCI 双卡容器中运行。
set -euo pipefail

project=/mnt/afs/260010023/projects/rl-final-progress
if [[ ! -r "$project/scripts/course_env.sh" ]]; then
    printf '找不到项目环境。请确认个人盘已挂载到 /mnt/afs/260010023。\n' >&2
    exit 1
fi
cd "$project"

run_dir="$project/runs/progress2-spatial-v1"
trainer=scripts/progress2/run.sh
stage="启动检查"
trap 'rc=$?; printf "停止于「%s」，退出码 %d。请查看上方日志。\n" "$stage" "$rc" >&2' ERR
for entry in scripts/sim_cpu.sh scripts/check_sim_cpu.py scripts/pi05_probe.sh "$trainer"; do
    if [[ ! -r "$entry" ]]; then
        printf '缺少项目文件 %s/%s\n' "$project" "$entry" >&2
        exit 1
    fi
done

stage="CPU 仿真与动作验证"
printf '\n[1/3] %s。使用 CPU 渲染相机、运行 Pi0.5 并执行动作。\n' "$stage"
# GPU 掩码只作用于这个子进程，后续训练继承调度器分配的设备。
CUDA_VISIBLE_DEVICES='' bash scripts/sim_cpu.sh --pi05-cpu

stage="双卡环境与 NCCL 通信检查"
printf '\n[2/3] %s。\n' "$stage"
args=(--run-dir "$run_dir" --tasks 0 1 2 6)
bash "$trainer" --check "${args[@]}"

stage="双卡联合训练与验证"
printf '\n[3/3] %s。4 个任务，16 条训练轨迹，4 条验证轨迹。\n' "$stage"
bash "$trainer" "${args[@]}"
printf '\n实验结果保存在 %s/summary.json\n' "$run_dir"
