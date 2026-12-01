"""Single-node, matched-reward experiment on the existing CCI course project."""
import argparse
import concurrent.futures
import csv
from contextlib import contextmanager
import hashlib
import json
import math
import os
from pathlib import Path
import re
import signal
import socket
import subprocess
import sys
import time

from yaml import safe_dump

PROJECT = Path(os.environ["RL_PROJECT"])
sys.path.insert(0, str(PROJECT / "src/AgenticRoboRL/rl"))
import local_ctl as ctl
from adapters.rpent_libero import read_verdict

SFT = Path(os.environ["SFT_CKPT"]).resolve()
ARMS = ("binary", "progress")
REFERENCE = PROJECT / "runs/rpent-progress-1zD4YXMh"
TRAIN_IDS, VAL_IDS, TEST_IDS = (13, 14, 15, 16), (46, 47, 48), (1, 2, 3, 4, 5)


def read(path):
    return json.loads(path.read_text())


def save(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    ctl.write_json(path, data)


def configuration(arm, device, slot, base_port):
    cfg = ctl.HC.load(PROJECT / f"config/course/{arm}.yaml")
    ports = {str(old): str(base_port + 4 * slot + offset)
             for offset, old in enumerate((18171, 18271, 18371, 18471))}

    def change_ports(cmd):
        return re.sub(r"\b(?:18171|18271|18371|18471)\b", lambda m: ports[m[0]], cmd)

    model = cfg["model"]
    model["serve_cmd"] = change_ports(model["serve_cmd"].replace("CUDA_VISIBLE_DEVICES=0", f"CUDA_VISIBLE_DEVICES={device}"))
    for key in ("url", "ready_url"):
        model[key] = change_ports(model[key])
    cfg["proxy_port"] = int(ports["18271"])
    for service in cfg["services"]:
        # Both RPent services accept an inherited CUDA mask when this flag is omitted.
        service["cmd"] = f"CUDA_VISIBLE_DEVICES={device} " + change_ports(service["cmd"].replace("--cuda-device 0", ""))
    for key in ("episode", "eval"):
        cmd = change_ports(cfg[key]["cmd"])
        for flag, value in (("max-turns", 16), ("max-tokens", 4096), ("planner-timeout-s", 1500)):
            cmd, count = re.subn(rf"--{flag}\s+\d+", f"--{flag} {value}", cmd)
            if count != 1:
                raise ValueError(f"Unexpected --{flag} in {key}.cmd")
        cfg[key]["cmd"] = cmd
    cfg["episode"]["env"]["CUDA_VISIBLE_DEVICES"] = device
    cfg["episode"]["timeout_s"] = 1680
    cfg["train"]["cmd"] = f"CUDA_VISIBLE_DEVICES={device} " + cfg["train"]["cmd"]
    cfg["tasks_list"][0].update(init_ids=list(TRAIN_IDS), val_init_ids=list(VAL_IDS), eval_init_ids=list(TEST_IDS))
    return cfg


def verdict(directory):
    paths = list(directory.glob("transcript_*.json"))
    if len(paths) != 1:
        return None
    rec = read_verdict(paths[0])
    if rec["failure_kind"] == "infrastructure" or rec["progress_steps_total"] != 2 or not rec["turns_used"]:
        return None
    return rec


def rotate(path):
    path.rename(path.with_name(f"{path.name}.stale_{time.time_ns()}"))


def check_stop(root):
    if (root / "STOP").exists():
        raise RuntimeError(f"Stop requested. Completed work is saved in {root}")


@contextmanager
def claim_run(root):
    # AFS may acknowledge independent flock() calls on the same inode. mkdir is atomic.
    guard = root / ".running"
    try:
        guard.mkdir()
    except FileExistsError:
        raise RuntimeError(f"Run directory is already claimed. Check {guard}/owner.json") from None
    owner = guard / "owner.json"
    try:
        save(owner, {"host": socket.gethostname(), "pid": os.getpid(), "started": time.time()})
        yield
    finally:
        owner.unlink(missing_ok=True)
        guard.rmdir()


def collect(root, stage, cfg, weights, version, pairs, round_index, evaluation):
    """A worker owns one model stack and its own ports. Episode paths are disjoint."""
    check_stop(root)
    jobs = []
    task = cfg["tasks_list"][0]
    for init, attempt in pairs:
        job = ctl.HC.episode_vars(cfg, task, init, attempt, stage / "eps", str(weights),
                                  {"round": round_index, "run_dir": str(root), "weights0": str(SFT)}, direct=evaluation)
        jobs.append(job)
    if evaluation:
        cfg["episode"]["cmd"] = cfg["eval"]["cmd"]
    pending = []
    for job in jobs:
        directory = Path(job["episode_dir"])
        if (directory / "episode_done.json").is_file() and not (directory/"invalid-records").exists() and verdict(directory):
            if evaluation or any((directory / "rl_turns").glob("turn_*.json.gz")):
                continue
        if directory.exists():
            rotate(directory)
        pending.append(job)
    if pending:
        base = cfg["proxy_port"] - 1
        for port in range(base, base + 4):
            with socket.socket() as sock:
                sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
                sock.bind(("127.0.0.1", port))
        logdir = stage / "logs" / str(base)
        started = time.time()
        stack = ctl.Stack(cfg, stage / "eps", logdir, str(weights), version, root, proxy=not evaluation)
        try:
            infos = ctl.run_episodes(cfg, pending, stack, root / "STOP")
            if any("skipped" in info for info in infos):
                raise RuntimeError("STOP requested")
        finally:
            stack.stop()
            save(logdir / f"allocation-{time.time_ns()}.json", {"seconds": time.time()-started, "jobs": len(pending)})
    records = []
    for job in jobs:
        directory = Path(job["episode_dir"])
        record = verdict(directory)
        if record is None:
            raise RuntimeError(f"Incomplete or infrastructure-failed episode: {directory}. Resume the same run.")
        info = read(directory / "episode_done.json")
        records.append({"init": job["init_id"], "attempt": job["attempt"], "success": int(record["solved"]),
                        "milestones": record["progress_steps_completed"], "calls": record["turns_used"],
                        "seconds": round(info["t_end"] - info["t_start"], 2), "error": record["error"],
                        "transcript": str(next(directory.glob("transcript_*.json")))})
    return records


def learn(root, stage, eps, cfg, previous, index, expected):
    check_stop(root)
    summary = stage / "update.json"
    if summary.is_file():
        last = read(summary)
        if not last["samples"] or (Path(last["weights"]) / "COMPLETE").is_file():
            return last
    stage.mkdir(parents=True, exist_ok=True)
    build = stage / "build"
    stats = ctl.build_samples(cfg, eps, build, stage, ctl.version(index), index)
    if stats["status"] != {"valid": expected}:
        if eps == stage / "eps":
            for row in stats["episode_table"]:
                if row["status"] != "valid":
                    job = ctl.HC.episode_vars(cfg, cfg["tasks_list"][0], row["seed"], row["attempt"],
                                             eps, str(previous), {"round": index, "run_dir": str(root), "weights0": str(SFT)})
                    directory = Path(job["episode_dir"])
                    if directory.is_dir():
                        (directory / "invalid-records").touch()
        raise RuntimeError(f"Unusable training records {stats['status']}. See {build}.")
    weights = previous
    grad = None
    if stats["samples"]:
        weights = stage / "weights"
        if not (weights / "COMPLETE").is_file():
            if weights.exists():
                rotate(weights)
            cmd, cwd = ctl.train_command(cfg, build, str(previous), str(SFT), weights, index, root)
            started = time.time()
            try:
                with (stage / "train.log").open("a") as log:
                    subprocess.run(cmd, cwd=cwd, shell=True, stdout=log, stderr=subprocess.STDOUT, check=True)
            finally:
                save(stage / f"train-allocation-{time.time_ns()}.json", {"seconds": time.time()-started})
        report = read(weights / "round_log.json")
        grad = report["history"][-1]["grad_norm"]
        if (not (weights / "COMPLETE").is_file() or report["gate_b"]["gate_a_bad"] or
                report["steps"] != 1 or not math.isfinite(grad) or grad <= 0):
            raise RuntimeError(f"Checkpoint or optimizer verification failed: {weights}")
    result = {"weights": str(weights), "samples": stats["samples"], "grad_norm": grad,
              "groups": stats["groups_used"], "episodes": stats["episode_table"]}
    save(summary, result)
    return result


def evaluate(root, stage, cfg, weights, pairs):
    rows = collect(root, stage, cfg, weights, stage.name, pairs, 0, True)
    return rows


def mini(root, devices, port):
    src = REFERENCE / "rounds/r0/eps"
    initial = read(REFERENCE / "state.json")
    if Path(initial["weights"]["v000"]).resolve() != SFT:
        raise ValueError("The recorded trajectories belong to a different SFT checkpoint")
    results = {}
    for arm in ARMS:
        cfg = configuration(arm, devices[0], 0, port)
        results[arm] = learn(root, root / arm, src, cfg, SFT, 0, 2)
    if results["binary"]["samples"] != 0 or results["progress"]["samples"] != 4:
        raise ValueError("Unexpected matched replay result on the known two episodes")
    cfg = configuration("progress", devices[0], 0, port)
    weights = Path(results["progress"]["weights"])
    rows = evaluate(root, root / "eval-v001", cfg, weights, [(45, 0)])
    save(root / "summary.json", {"mode": "mini", "source_episodes": str(src), "new_training_rollouts": 0,
                                 "updates": results, "fresh_evaluation": rows})


def batch(function, jobs):
    with concurrent.futures.ThreadPoolExecutor(max_workers=len(jobs)) as pool:
        futures = [pool.submit(function, *job) for job in jobs]
        return [future.result() for future in futures]


def scores(rows):
    n = len(rows)
    return {"valid": n, "successes": sum(r["success"] for r in rows),
            "lifted": sum(r["milestones"] >= 1 for r in rows),
            "over_plate": sum(r["milestones"] == 2 for r in rows),
            "failed_after_progress": sum(r["milestones"] > 0 and not r["success"] for r in rows),
            "unsolved_at_turn_limit": sum(r["calls"] >= 16 and not r["success"] for r in rows),
            "budget_errors": sum(any(t in (r["error"] or "").lower() for t in
                                  ("token limit", "maximum context", "context length", "timed out")) for r in rows),
            "mean_planner_calls": round(sum(r["calls"] for r in rows)/n, 1),
            "mean_seconds": round(sum(r["seconds"] for r in rows)/n, 1)}


def evaluation_phase(root, label, plans, ids, devices, port):
    jobs, owners = [], []
    results = {}
    for name, weights, slots in plans:
        rows_dir = root / "eval" / label / name
        results[name] = []
        for i, slot in enumerate(slots):
            pairs = [(init, 0) for init in ids[i::len(slots)]]
            if pairs:
                owners.append(name)
                cfg = configuration("progress", devices[slot], slot, port)
                jobs.append((root, rows_dir, cfg, weights, pairs))
    for name, records in zip(owners, batch(evaluate, jobs)):
        results[name].extend(records)
    reports = {}
    for name, rows in results.items():
        rows.sort(key=lambda r: r["init"])
        if [r["init"] for r in rows] != sorted(ids):
            raise RuntimeError(f"Evaluation split mismatch: {name}, {label}")
        report = {**scores(rows), "rows": rows}
        save(root / "eval" / label / name / "report.json", report)
        reports[name] = report
    return reports


def full(root, devices, port):
    # Use one physical GPU per inference stack. Each arm gets two stacks for rollouts.
    lanes = {"binary": (0, 1), "progress": (2, 3)}
    for arm, slots in lanes.items():
        for slot in slots:
            cfg = configuration(arm, devices[slot], slot, port)
            tasks = cfg.pop("tasks_list")
            cfg.pop("config_dir")
            if slot == 0:
                (root / "tasks.jsonl").write_text("".join(json.dumps(t)+"\n" for t in tasks))
            (root / f"worker-{slot}.yaml").write_text(safe_dump(cfg, sort_keys=False))
    pilot = evaluation_phase(root, "pilot", [("sft", SFT, (0,))], (45,), devices, port)["sft"]
    initial = evaluation_phase(root, "baseline", [("sft", SFT, (0, 1, 2))], VAL_IDS, devices, port)["sft"]
    previous = dict.fromkeys(ARMS, SFT)
    history = []
    task = configuration("binary", devices[0], 0, port)["tasks_list"][0]
    used = set()
    for index in range(2):
        groups = ctl.choose_groups([task], index, 2, used.copy(), 11)
        if len(groups) != 2:
            raise ValueError(f"Training pool exhausted in round {index}")
        used.update(map(tuple, groups))
        collect_jobs, train_jobs = [], []
        for arm in ARMS:
            stage = root / arm / f"r{index}"
            save(stage / "groups.json", groups)
            for (_, init), slot in zip(groups, lanes[arm]):
                cfg = configuration(arm, devices[slot], slot, port)
                collect_jobs.append((root, stage, cfg, previous[arm], ctl.version(index),
                                     [(init, 0), (init, 1)], index, False))
            slot = lanes[arm][0]
            train_jobs.append((root, stage, stage / "eps", configuration(arm, devices[slot], slot, port),
                               previous[arm], index, 4))
        ctl.log(f"Round {index+1}: four GPU rollout workers, groups {groups}")
        batch(collect, collect_jobs)
        updates = dict(zip(ARMS, batch(learn, train_jobs)))
        previous = {arm: Path(updates[arm]["weights"]) for arm in ARMS}
        plans = [(arm, previous[arm], lanes[arm]) for arm in ARMS]
        validation = evaluation_phase(root, f"round-{index+1}", plans, VAL_IDS, devices, port)
        history.append({"round": index+1, "episodes_per_arm": 4*(index+1), "updates": updates, "validation": validation})
        save(root / "history.json", history)
    winners = {}
    for arm in ARMS:
        best = max(history, key=lambda h: h["validation"][arm]["successes"])
        winners[arm] = {"round": best["round"], "weights": best["updates"][arm]["weights"]}
    plans = [("sft", SFT, (0, 1)), ("binary", Path(winners["binary"]["weights"]), (2,)),
             ("progress", Path(winners["progress"]["weights"]), (3,))]
    final = evaluation_phase(root, "test", plans, TEST_IDS, devices, port)
    allocations = sum(read(p)["seconds"] for p in root.rglob("*allocation-*.json"))
    save(root / "summary.json", {"mode": "full", "pilot": pilot, "sft_validation": initial, "rounds": history,
                                 "selected": winners, "test": final, "allocated_gpu_hours": round(allocations/3600, 3)})
    with (root / "metrics.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, ["split", "policy", "train_episodes", *scores(initial["rows"]).keys()])
        writer.writeheader()
        def row(split, name, n, rec):
            writer.writerow({"split":split, "policy":name, "train_episodes":n, **scores(rec["rows"])})
        row("validation", "sft", 0, initial)
        for h in history:
            for arm in ARMS:
                row("validation", arm, h["episodes_per_arm"], h["validation"][arm])
        for name, rec in final.items():
            row("test", name, 0 if name=="sft" else 4*winners[name]["round"], rec)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("mode", choices=("mini", "pilot", "full"))
    ap.add_argument("--run-dir", type=Path, required=True)
    ap.add_argument("--port-base", type=int, default=19520)
    args = ap.parse_args()
    root = args.run_dir.resolve()
    if not re.fullmatch(r"[a-zA-Z0-9_/.-]+", str(root)):
        ap.error("Use a run directory with shell-safe characters")
    root.mkdir(parents=True, exist_ok=True)
    count = 4 if args.mode == "full" else 1
    if not 1024 <= args.port_base <= 65536 - 4*count:
        ap.error("--port-base is out of range")
    mask = os.environ.get("CUDA_VISIBLE_DEVICES")
    gpu_count = int(subprocess.check_output([str(Path(os.environ["PLANNER_ENV"])/"bin/python"), "-c",
                    "import torch;print(torch.cuda.device_count())"], text=True).strip())
    devices = mask.split(",") if mask is not None else list(map(str, range(gpu_count)))
    if gpu_count < count or len(devices) < count:
        ap.error(f"{args.mode} needs {count} visible GPU(s), PyTorch sees {gpu_count}")
    devices = devices[:count]
    if len(set(devices)) != count or any(not re.fullmatch(r"(?:[0-9]+|GPU-[a-fA-F0-9-]+)", d) for d in devices):
        ap.error(f"Unsupported CUDA device mask: {devices}")
    manifest = {"mode": "mini" if args.mode == "mini" else "full", "sft": str(SFT), "train": TRAIN_IDS, "val": VAL_IDS, "test": TEST_IDS,
                "turns": 16, "tokens": 4096, "seed": 11, "config_sha256": {
                    arm: hashlib.sha256((PROJECT/f"config/course/{arm}.yaml").read_bytes()).hexdigest() for arm in ARMS}}
    with claim_run(root):
        mf = root / "manifest.json"
        if mf.exists() and read(mf) != json.loads(json.dumps(manifest)):
            ap.error("Existing run has a different configuration; choose a new run directory")
        save(mf, manifest)
        if (root/"STOP").exists():
            ap.error(f"STOP is present in {root}")
        def stop_after_current_work(signum, frame):
            (root/"STOP").touch()
            ctl.log(f"Signal {signum}: finishing active work before releasing the GPU(s)")
        signal.signal(signal.SIGTERM, stop_after_current_work)
        signal.signal(signal.SIGINT, stop_after_current_work)
        ctl.log(f"{args.mode} run {root}, CUDA devices {devices}")
        if args.mode == "mini":
            mini(root, devices, args.port_base)
        elif args.mode == "pilot":
            evaluation_phase(root, "pilot", [("sft", SFT, (0,))], (45,), devices, args.port_base)
            ctl.log(f"Pilot saved: {root/'eval/pilot/sft/report.json'}")
            return
        else:
            full(root, devices, args.port_base)
        ctl.log(f"Results: {root/'summary.json'}")


if __name__ == "__main__":
    main()
