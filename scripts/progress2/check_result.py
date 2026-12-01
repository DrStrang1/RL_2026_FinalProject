"""Read-only acceptance check for the default four-task course run."""
import argparse
import json
import math
from pathlib import Path
import sys

PROJECT = Path("/mnt/afs/260010023/projects/rl-final-progress")
TASKS = (0, 1, 2, 6)
SUITE = "libero_spatial_task"
INITIAL = PROJECT / "runs/reward-mini-20261128-v1/progress/weights"


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def require(ok, message):
    if not ok:
        raise ValueError(message)


def check_round(stage, seed):
    stats = read(stage / "build/round_stats.json")
    update = read(stage / "update.json")
    rows = stats["episode_table"]
    expected = {(t, a) for t in TASKS for a in (0, 1)}
    by_attempt = {(r["task"], r["attempt"]): r for r in rows}
    require(len(rows) == 8 and set(by_attempt) == expected and stats["status"] == {"valid": 8},
            f"{stage.name} 的有效训练轨迹不齐")
    require(stats["mode"] == "rloo" and stats["reward_mode"] == "progress" and
            math.isclose(stats["progress_weight"], 0.2), f"{stage.name} 奖励配置有误")
    shaped_groups = set()
    for (task, attempt), row in by_attempt.items():
        peer = by_attempt[task, 1-attempt]
        terminal, milestones = row["reward_terminal"], row["progress_steps_completed"]
        require(row["suite"] == SUITE and row["seed"] == seed and row["status"] == "valid",
                f"{stage.name} 的任务、初态或状态有误")
        require(terminal in (0, 1) and milestones in (0, 1, 2) and row["progress_steps_total"] == 2,
                f"{stage.name} 的终局分或里程碑计数有误")
        require(math.isclose(row["reward"], terminal + 0.1*milestones, abs_tol=1e-7) and
                math.isclose(row["advantage"], row["reward"] - peer["reward"], abs_tol=1e-7),
                f"{stage.name} 任务 {task} 尝试 {attempt} 的奖励或优势算错")
        if not math.isclose(row["advantage"], terminal-peer["reward_terminal"], abs_tol=1e-7):
            shaped_groups.add(task)
    samples = [json.loads(line) for line in (stage / "build/samples.jsonl").read_text().splitlines() if line.strip()]
    for sample in samples:
        suite, task, init = sample["group"]
        ep = Path(sample["episode_dir"])
        name = ep.name
        require(name in ("attempt_00", "attempt_01") and suite == SUITE and task in TASKS and init == seed,
                f"{stage.name} 训练样本的任务、初态或尝试编号有误")
        row = by_attempt[task, int(name[-2:])]
        require(math.isclose(sample["advantage"], row["advantage"], abs_tol=1e-7) and
                math.isclose(sample["reward"], row["reward"], abs_tol=1e-7) and sample["advantage"] != 0 and
                (ep/"rl_turns"/sample["turn_file"]).is_file(), f"{stage.name} 的训练样本与原始记录不一致")
    require(stats["samples"] == update["samples"] == len(samples), f"{stage.name} 样本数不一致")
    steps = update["optimizer_steps"]
    require(steps == math.ceil(len(samples)/8), f"{stage.name} 优化步数与样本数不一致")
    norms = []
    if steps:
        weights = Path(update["weights"])
        require(weights.resolve() == (stage/"weights").resolve(), f"{stage.name} 权重路径有误")
        for f in ("COMPLETE", "course_adapter/adapter_model.safetensors", "course_optimizer.pt", "model.safetensors"):
            require((weights/f).is_file() and (weights/f).stat().st_size > 0, f"缺少权重文件 {weights/f}")
        report = read(weights/"round_log.json")
        norms = [s["grad_norm"] for s in report["history"]]
        require(report["world_size"] == 2 and report["gate_b"]["gate_a_bad"] == 0 and
                report["samples"] == len(samples) and report["steps"] == len(norms) == steps and
                all(math.isfinite(v) and v >= 0 for v in norms), f"{stage.name} 的双卡训练记录校验失败")
    contributing = {s["group"][1] for s in samples} & shaped_groups
    print(f"{stage.name}：8 条有效轨迹，{len(samples)} 个训练样本，{steps} 次更新；"
          f"{len(shaped_groups)}/4 组的优势受到进度奖励影响，其中 {len(contributing)} 组进入训练。")
    return update, norms


def check_validation(v):
    rows = v["rows"]
    require(v["valid"] == len(rows) == 4 and {r["task"] for r in rows} == {f"{SUITE}/{t}" for t in TASKS},
            "验证任务不齐")
    for r in rows:
        tr = read(Path(r["transcript"]))
        require(r["init"] == 46 and r["attempt"] == 0 and r["success"] in (0, 1) and
                r["milestones"] in (0, 1, 2) and tr["solved"] == bool(r["success"]) and
                tr["progress_steps_completed"] == r["milestones"] and tr["progress_steps_total"] == 2,
                f"验证记录不一致：{r['task']}")
    for field, value in (("successes", sum(r["success"] for r in rows)),
                         ("lifted", sum(r["milestones"] >= 1 for r in rows)),
                         ("over_plate", sum(r["milestones"] == 2 for r in rows))):
        require(v[field] == value, f"验证汇总 {field} 不一致")
    print(f"预留初态 46：成功放置 {v['successes']}/4，抬起 {v['lifted']}/4，到盘子上方 {v['over_plate']}/4。")
    example = next((r for r in rows if r["milestones"] and not r["success"]), None)
    if example:
        print("可供分析的中途有进展但最终失败的轨迹：", example["transcript"])


def adapter_changed(start, end):
    import torch
    from safetensors.torch import load_file
    name = "course_adapter/adapter_model.safetensors"
    a, b = load_file(str(start/name), device="cpu"), load_file(str(end/name), device="cpu")
    require(bool(a) and a.keys() == b.keys(), "起点与最终 LoRA 参数名不匹配")
    for key in a:
        require(a[key].shape == b[key].shape and torch.isfinite(b[key]).all().item(), f"无效参数 {key}")
    return any(not torch.equal(a[k], b[k]) for k in a)


def main(root):
    summary = read(root/"summary.json")
    require(summary["training_episodes"] == 16 and set(summary["task_ids"]) == {f"{SUITE}/{t}" for t in TASKS},
            "汇总与默认四任务配置不一致")
    manifest = read(root/"manifest.json")
    require(manifest["gpu_count"] == 2, "运行配置不是双卡")
    require(Path(manifest["starting_weights"]).resolve() == INITIAL.resolve(), "起始策略与方案不一致")
    previous, updates, norms = INITIAL, [], []
    for index, seed in enumerate((13, 14), start=1):
        u, grads = check_round(root/f"round-{index}", seed)
        weights = Path(u["weights"])
        require(u["optimizer_steps"] or weights.resolve() == previous.resolve(), "零更新轮未沿用上轮权重")
        previous = weights
        updates.append(u)
        norms.extend(grads)
    steps = sum(u["optimizer_steps"] for u in updates)
    require(summary["rounds"] == updates and summary["optimizer_steps"] == steps and
            summary["updated_this_run"] == bool(steps) and Path(summary["weights"]).resolve() == previous.resolve(),
            "汇总与逐轮更新记录不一致")
    check_validation(summary["validation"])
    require(steps > 0, "流程已走完，但本次双卡运行没有产生优化更新")
    require(any(g > 0 for g in norms) and adapter_changed(INITIAL, previous), "未观察到非零梯度及最终 LoRA 参数变化")
    print(f"简化版技术验收通过。双卡共 {steps} 个优化步，已核对最终 LoRA 参数变化。")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path, nargs="?", default=PROJECT/"runs/progress2-spatial-v1")
    args = parser.parse_args()
    if not (args.run_dir/"summary.json").is_file():
        sys.exit("待验收：尚无最终 summary.json。请先查看训练日志。")
    try:
        main(args.run_dir)
    except (OSError, ValueError, KeyError, TypeError, RuntimeError) as exc:
        sys.exit(f"技术验收未通过：{exc}")
