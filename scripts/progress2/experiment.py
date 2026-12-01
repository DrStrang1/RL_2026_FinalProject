"""Train one progress-reward Qwen3.5-9B policy on two local GPUs."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import re
import signal
import subprocess
import sys

HERE = Path(__file__).resolve().parent
PROJECT = Path(os.environ["RL_PROJECT"])
sys.path.insert(0, str(PROJECT / "scripts/reward-experiment"))
import reward_experiment as rt

REPO = PROJECT / "src/AgenticRoboRL"
START = PROJECT / "runs/reward-mini-20261128-v1/progress/weights"
CATALOG = REPO / "harnesses/rpent_libero/tasks.jsonl"
COMPILER = "/mnt/afs/260010023/conda/envs/zetta_rsi/bin/x86_64-conda-linux-gnu-g++"
TRAIN_INITS, VALID_INIT = (13, 14), 46
DEFAULT_TASKS = [0, 1, 2, 6]
BATCH_SIZE = 8
GPU_COUNT = 2


def selected_tasks(ids):
    catalog = {row["task"]: row for row in rt.ctl.HC.load_tasks(CATALOG)
               if row["suite"] == "libero_spatial_task"}
    if not ids or len(set(ids)) != len(ids) or any(i not in catalog for i in ids):
        raise ValueError(f"Choose distinct task numbers from {sorted(catalog)}")
    tasks = [catalog[i] for i in ids]
    if any(not set(TRAIN_INITS) <= set(t["init_ids"]) or VALID_INIT not in t["val_init_ids"] for t in tasks):
        raise ValueError("The requested initial states are outside the project's train/validation splits")
    return tasks


def check_initial_states(tasks):
    cfg = rt.ctl.HC.load(PROJECT / "config/course/progress.yaml")
    env = dict(os.environ, **cfg["episode"]["env"])
    env["CUDA_VISIBLE_DEVICES"] = ""
    probe = (
        "import sys\n"
        "from rlinf.envs.libero.utils import benchmark\n"
        "suite = benchmark.get_benchmark('libero_spatial_task')()\n"
        "for task in map(int, sys.argv[1:]):\n"
        "    n = len(suite.get_task_init_states(task))\n"
        f"    if n <= {max(*TRAIN_INITS, VALID_INIT)}:\n"
        "        sys.exit(f'Task {task} has {n} initial states. Choose another task.')\n"
    )
    subprocess.run([str(Path(os.environ["RPENT_ENV"]) / "bin/python"), "-c", probe,
                    *[str(t["task"]) for t in tasks]], cwd=cfg["episode"]["cwd"], env=env, check=True)


def rollout_phase(root, stage, tasks, devices, port, previous, index, init, evaluation):
    rows = []
    for offset in range(0, len(tasks), GPU_COUNT):
        wave = tasks[offset:offset+GPU_COUNT]
        rt.ctl.log(f"{stage.name}: tasks {[t['task'] for t in wave]} on devices {devices[:len(wave)]}")
        jobs = []
        for slot, task in enumerate(wave):
            cfg = rt.configuration("progress", devices[slot], slot, port)
            cfg["tasks_list"] = [task]
            pairs = [(init, 0)] if evaluation else [(init, 0), (init, 1)]
            jobs.append((root, stage, cfg, previous, rt.ctl.version(index), pairs, index, evaluation))
        for task, records in zip(wave, rt.batch(rt.collect, jobs)):
            rows.extend(dict(record, task=task["task_id"]) for record in records)
    return rows


def train_command(devices, samples, previous, weights):
    if len(devices) != GPU_COUNT or len(set(devices)) != GPU_COUNT:
        raise ValueError("The two-GPU trainer needs two distinct devices")
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=",".join(devices), CXX=COMPILER)
    cmd = [str(Path(env["TRAIN_ENV"]) / "bin/torchrun"), "--standalone", "--nnodes=1", f"--nproc_per_node={GPU_COUNT}",
           str(HERE / "train_lora.py"), "--samples", str(samples), "--model_path", str(rt.SFT),
           "--ref_files", str(rt.SFT), "--previous-policy", str(previous), "--output_dir", str(weights),
           "--lora-rank", "8", "--gpus_per_node", str(GPU_COUNT), "--global_batch", str(BATCH_SIZE),
           "--lr", "0.0002", "--ce_chunk", "256", "--dataloader_workers", "0"]
    return cmd, env


def train(devices, build, previous, weights, stage):
    cmd, env = train_command(devices, build / "samples.jsonl", previous, weights)
    with (stage / "train.log").open("a") as log:
        subprocess.run(cmd, env=env, cwd=REPO, stdout=log, stderr=subprocess.STDOUT, check=True)


def checkpoint_files(weights):
    return (weights / "COMPLETE", weights / "model.safetensors", weights / "course_optimizer.pt",
            weights / "course_adapter/adapter_model.safetensors", weights / "course_adapter/adapter_config.json")


def update(root, stage, tasks, init, devices, port, previous, index):
    rt.check_stop(root)
    cfg = rt.configuration("progress", devices[0], 0, port)
    build = stage / "build"
    stats = rt.ctl.build_samples(cfg, stage / "eps", build, stage, rt.ctl.version(index), index)
    expected = {(t["suite"], t["task"], init, a) for t in tasks for a in (0, 1)}
    actual = set()
    for row in stats["episode_table"]:
        key = row["suite"], row["task"], row["seed"], row["attempt"]
        actual.add(key)
        if key in expected and row["status"] != "valid":
            task = next(t for t in tasks if t["task"] == row["task"])
            job = rt.ctl.HC.episode_vars(cfg, task, init, row["attempt"], stage / "eps", str(previous),
                                        {"round": index, "run_dir": str(root), "weights0": str(rt.SFT)})
            (Path(job["episode_dir"]) / "invalid-records").touch()
    if actual != expected or stats["status"] != {"valid": len(expected)} or stats["groups"] != len(tasks):
        raise RuntimeError(f"Incomplete task groups. See {build}/round_stats.json and resume this run")
    samples = stats["samples"]
    weights, steps, norms = previous, 0, []
    if samples:
        weights = stage / "weights"
        if not (weights / "COMPLETE").is_file():
            if weights.exists():
                rt.rotate(weights)
            train(devices, build, previous, weights, stage)
        report = rt.read(weights / "round_log.json")
        steps = report["steps"]
        norms = [s["grad_norm"] for s in report["history"]]
        if (not all(p.is_file() for p in checkpoint_files(weights)) or report["world_size"] != GPU_COUNT
                or report["samples"] != samples or report["gate_b"]["gate_a_bad"]
                or steps != math.ceil(samples/BATCH_SIZE) or len(norms) != steps
                or not all(math.isfinite(g) for g in norms)):
            raise RuntimeError(f"Checkpoint failed validation: {weights}")
    result = {"weights": str(weights), "groups": stats["groups_used"], "samples": samples,
              "optimizer_steps": steps, "grad_norms": norms}
    rt.save(stage / "update.json", result)
    return result


def run(root, tasks, devices, port):
    previous = START
    history = []
    for index, init in enumerate(TRAIN_INITS, 1):
        stage = root / f"round-{index}"
        rt.ctl.log(f"Round {index}: sampling {len(tasks)} tasks, initial state {init}")
        rows = rollout_phase(root, stage, tasks, devices, port, previous, index, init, False)
        rt.save(stage / "rollouts.json", rows)
        info = update(root, stage, tasks, init, devices, port, previous, index)
        previous = Path(info["weights"])
        rt.ctl.log(f"Round {index}: {info['samples']} eligible turns, {info['optimizer_steps']} optimizer steps")
        history.append(info)
    eval_rows = rollout_phase(root, root / "validation", tasks, devices, port, previous, len(history)+1, VALID_INIT, True)
    total = sum(r["optimizer_steps"] for r in history)
    result = {"task_ids": [t["task_id"] for t in tasks], "training_episodes": len(tasks)*2*len(history),
              "optimizer_steps": total, "updated_this_run": total > 0, "rounds": history, "weights": str(previous),
              "validation": {**rt.scores(eval_rows), "rows": eval_rows}}
    rt.save(root / "summary.json", result)
    rt.ctl.log(f"Completed with {total} optimizer steps. Validation: {result['validation']['successes']}/{len(eval_rows)}. {root}/summary.json")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--tasks", type=int, nargs="+", default=DEFAULT_TASKS)
    ap.add_argument("--run-dir", type=Path, default=PROJECT / "runs/progress2-spatial-v1")
    ap.add_argument("--port-base", type=int, default=19580)
    ap.add_argument("--check", action="store_true", help="check paths and device allocation, then exit")
    args = ap.parse_args()
    tasks = selected_tasks(args.tasks)
    root = args.run_dir.resolve()
    if not re.fullmatch(r"[a-zA-Z0-9_/.-]+", str(root)) or not 1024 <= args.port_base <= 65536-4*GPU_COUNT:
        ap.error("Invalid run directory or port range")
    required = [*checkpoint_files(START), rt.SFT / "model.safetensors", Path(COMPILER),
                Path(os.environ["TRAIN_ENV"]) / "bin/torchrun", Path(os.environ["SAM3_CHECKPOINT"]),
                Path(os.environ["PI05_CHECKPOINT"]), PROJECT / "config/course/progress.yaml"]
    for path in required:
        if not path.exists():
            ap.error(f"Missing project dependency: {path}")
    check_initial_states(tasks)
    count = int(subprocess.check_output([str(Path(os.environ["TRAIN_ENV"]) / "bin/python"),
                                         "-c", "import torch;print(torch.cuda.device_count())"], text=True).strip())
    mask = os.environ.get("CUDA_VISIBLE_DEVICES")
    devices = mask.split(",") if mask is not None else list(map(str, range(count)))
    devices = devices[:GPU_COUNT]
    print(f"Tasks {args.tasks}, {len(tasks)*4} training episodes, {len(tasks)} validation episodes; "
          f"PyTorch sees {count} GPU(s). Starting checkpoint: {START}", flush=True)
    if count < GPU_COUNT or len(set(devices)) != GPU_COUNT or any(not re.fullmatch(r"(?:\d+|GPU-[0-9a-fA-F-]+)", d) for d in devices):
        ap.exit(2, "This run requires two visible GPUs on one node.\n")
    os.environ["CUDA_VISIBLE_DEVICES"] = ",".join(devices)
    print(f"Using only CUDA devices {devices}", flush=True)
    if args.check:
        cmd, env = train_command(devices, Path("."), START, Path("."))
        launcher = cmd[:cmd.index(str(HERE / "train_lora.py"))]
        subprocess.run([*launcher, str(HERE / "distributed_lora.py")], env=env, check=True)
        print(f"Two-rank NCCL check passed on devices {devices}")
        return
    manifest = {"gpu_count": GPU_COUNT, "tasks": args.tasks, "train_init": list(TRAIN_INITS), "validation_init": VALID_INIT,
                "attempts_per_group": 2, "starting_weights": str(START), "sft": str(rt.SFT),
                "sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in
                           (HERE / "experiment.py", HERE / "train_lora.py", HERE / "distributed_lora.py",
                            Path(rt.__file__), PROJECT / "config/course/progress.yaml")}}
    root.mkdir(parents=True, exist_ok=True)
    with rt.claim_run(root):
        mf = root / "manifest.json"
        if mf.exists() and rt.read(mf) != manifest:
            ap.error("Existing run has a different configuration. Choose another --run-dir")
        rt.save(mf, manifest)
        rt.check_stop(root)
        for sig in (signal.SIGINT, signal.SIGTERM):
            signal.signal(sig, lambda *_: (root / "STOP").touch())
        run(root, tasks, devices, args.port_base)


if __name__ == "__main__":
    main()
