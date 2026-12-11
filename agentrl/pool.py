"""并行执行：一局一个子进程。

为什么不用 multiprocessing / threads：

- Windows 用 spawn，``python -m agentrl`` 会重新执行 ``__main__``，容易自举爆炸。
- 线程里跑 runtime 没问题，但一局可能卡在 HTTP 上；线程杀不掉，进程能杀。
- 子进程天然带超时、带隔离、带环境变量，出问题不影响整批。

代价是每局一次解释器启动（几十毫秒）。这个开销在"每局几百次模型调用"面前
可以忽略，在基准测试里也会如实算进吞吐。

确定性：``episode_seed = sha256(f"{base_seed}:{index}")``，与执行顺序、并发度无关。
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Iterable

from .util import dump_json, ensure_dir, repo_root, sha256_text, short_id


def episode_seed(base_seed: int, index: int) -> int:
    digest = sha256_text(f"{base_seed}:{index}")
    return int(digest[:8], 16)


def _write_job(job: dict, directory: Path) -> Path:
    path = directory / f"job-{job['episode_id']}.json"
    dump_json(path, job)
    return path


def isolated_episode(
    job: dict,
    *,
    timeout: float = 180.0,
    python: str | None = None,
    cwd: str | Path | None = None,
) -> dict:
    """跑一局，返回结果 dict。超时/崩溃都会变成结构化结果，不抛异常。"""
    root = Path(cwd) if cwd is not None else repo_root()
    executable = python or sys.executable
    # 不用 tempfile：Windows 沙箱下系统临时目录的清理会被拒绝访问，
    # 用仓库内的 .agentrl/tmp 既可控也能留下来事后查。
    directory = ensure_dir(root / ".agentrl" / "tmp" / short_id(f"{job.get('episode_id')}-{time.time()}", 12))
    try:
        job_path = _write_job(job, directory)
        out_path = directory / "result.json"
        command = [
            executable,
            "-m",
            "agentrl",
            "_episode",
            "--job",
            str(job_path),
            "--out",
            str(out_path),
        ]
        env = dict(os.environ)
        env["PYTHONPATH"] = str(root) + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
        env["PYTHONUTF8"] = "1"
        started = time.perf_counter()
        try:
            completed = subprocess.run(
                command,
                cwd=str(root),
                env=env,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=timeout,
            )
        except subprocess.TimeoutExpired:
            return {
                "episode_id": job.get("episode_id"),
                "task_id": job.get("task_id"),
                "success": False,
                "done": False,
                "error": f"timeout after {timeout}s",
                "duration_ms": int((time.perf_counter() - started) * 1000),
                "steps": [],
            }
        duration_ms = int((time.perf_counter() - started) * 1000)
        if completed.returncode != 0 or not out_path.exists():
            return {
                "episode_id": job.get("episode_id"),
                "task_id": job.get("task_id"),
                "success": False,
                "done": False,
                "error": (completed.stderr or completed.stdout or "子进程无输出").strip()[-2000:],
                "returncode": completed.returncode,
                "duration_ms": duration_ms,
                "steps": [],
            }
        result = json.loads(out_path.read_text(encoding="utf-8"))
        result.setdefault("duration_ms", duration_ms)
        return result
    finally:
        shutil.rmtree(directory, ignore_errors=True)


def run_batch(
    jobs: list[dict],
    *,
    workers: int = 4,
    timeout: float = 180.0,
    python: str | None = None,
) -> dict:
    """并行跑一批 episode，返回结果与吞吐统计。"""
    if not jobs:
        return {"results": [], "episodes": 0, "successes": 0, "success_rate": 0.0, "wall_seconds": 0.0}
    started = time.perf_counter()
    with ThreadPoolExecutor(max_workers=max(1, workers)) as executor:
        futures = [
            executor.submit(isolated_episode, job, timeout=timeout, python=python) for job in jobs
        ]
        results = [future.result() for future in futures]
    wall = time.perf_counter() - started
    successes = sum(1 for result in results if result.get("success"))
    failures = [result for result in results if result.get("error")]
    return {
        "results": results,
        "episodes": len(results),
        "successes": successes,
        "success_rate": round(successes / len(results), 4),
        "errors": len(failures),
        "wall_seconds": round(wall, 3),
        "episodes_per_minute": round(len(results) / wall * 60, 1) if wall > 0 else 0.0,
        "mean_duration_ms": int(sum(result.get("duration_ms", 0) for result in results) / len(results)),
    }


def make_jobs(
    tasks: Iterable[dict],
    spec_path: str | Path,
    *,
    policy: str = "random",
    base_seed: int = 0,
    variant: str | None = None,
) -> list[dict]:
    jobs = []
    for index, task in enumerate(tasks):
        jobs.append(
            {
                "episode_id": f"{index:06d}",
                "spec": str(spec_path),
                "task_id": task.get("id"),
                "variant": variant or task.get("variant"),
                "initial_state": task.get("initial_state"),
                "goal": task.get("goal"),
                "budget": task.get("budget"),
                "policy": policy,
                "seed": episode_seed(base_seed, index),
            }
        )
    return jobs
