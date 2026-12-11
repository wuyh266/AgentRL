"""命令行：框架的唯一入口。

    请用 ``python -m agentrl <命令>`` 运行（在仓库根目录下）。

每个命令对应一类工作：
    validate / summary   看 spec 对不对、缺多少
    replay               用录制的真实数据测虚拟环境（保真度）
    diff                 比两条轨迹
    generate             造题
    episode              跑一局
    bench                并行跑一批，量吞吐
    record               对着真实环境录 cassette
    _episode             内部：子进程跑一局（不要手动调用）

设计原则：每条命令都能 ``--json`` 输出，因为后面要拿去做图、进论文表格。
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

from . import generate, oracle, pool
from .driver import CassetteDriver, RecordDriver
from .errors import AgentRLError
from .runtime import Env
from .spec import EnvSpec
from .util import dump_json, import_string, load_json, repo_root


def _print(payload) -> None:
    print(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=False))


def _load_spec(path: str) -> EnvSpec:
    return EnvSpec.from_path(path)


def _ensure_import_path() -> None:
    root = str(repo_root())
    if root not in sys.path:
        sys.path.insert(0, root)


# --------------------------------------------------------------------- 命令


def cmd_validate(args: argparse.Namespace) -> int:
    spec = _load_spec(args.spec)
    summary = spec.summary()
    if args.json:
        _print(summary)
    else:
        coverage = summary["coverage"]
        print(f"{spec.env_id}  spec {spec.spec_version}  digest {summary['digest']}")
        print(f"  字段 {len(summary['fields'])}（可观测 {len(summary['observable_fields'])}）  动作 {len(summary['actions'])}")
        print(f"  状态 {coverage['states']}  转移 {coverage['pairs_modeled']}/{coverage['pairs_total']} = {coverage['rate']:.0%}")
        print(f"  证据 {summary['evidence']}")
        print(f"  variant {summary['variants']}  任务 {summary['tasks']}")
        if summary["unmodeled_sample"]:
            print(f"  未建模示例：")
            for entry in summary["unmodeled_sample"][:6]:
                print(f"    - {entry['action']} @ {entry['state'][:70]}…")
    return 0


def cmd_summary(args: argparse.Namespace) -> int:
    return cmd_validate(args)


def cmd_replay(args: argparse.Namespace) -> int:
    spec = _load_spec(args.spec)
    report = oracle.replay_cassette(spec, args.cassette, strict=not args.loose)
    if args.save:
        dump_json(args.save, report)
    if args.json:
        _print(report)
    else:
        print(f"{spec.env_id}  vs  {Path(args.cassette).name}")
        print(
            f"  一致率 {report['transition_agreement']:.0%}"
            f"（{report['compared_steps']} 步，状态 {report['state_agreement']:.0%}，接受性 {report['accept_agreement']:.0%}）"
        )
        for action, stat in report["by_action"].items():
            print(f"    {action:12s} {stat['matches']}/{stat['steps']}")
        for difference in report["differences"][:6]:
            print(f"  ! step {difference['index']} {difference['action']}: {difference['kind']}")
            for change in difference.get("state_diff", [])[:4]:
                print(f"      {change['field']}: 真实={change['expected']!r} 虚拟={change['actual']!r}")
        for error in report["errors"][:4]:
            print(f"  × step {error['index']} {error['action']}: {error['error']}")
    return 0 if report["transition_agreement"] >= (0.0 if args.allow_mismatch else 1.0) else 1


def cmd_diff(args: argparse.Namespace) -> int:
    reference = load_json(args.reference)
    candidate = load_json(args.candidate)
    fields = [field.strip() for field in args.fields.split(",")] if args.fields else None
    report = oracle.compare_trajectories(reference, candidate, observable=fields)
    _print(report)
    return 0 if report["transition_agreement"] >= 1.0 or args.allow_mismatch else 1


def cmd_generate(args: argparse.Namespace) -> int:
    spec = _load_spec(args.spec)
    goal = json.loads(args.goal) if args.goal else None
    tasks = generate.sample_tasks(
        spec,
        args.n,
        seed=args.seed,
        goal=goal,
        slack=args.slack,
        min_distance=args.min_distance,
        max_distance=args.max_distance,
    )
    verified = []
    for task in tasks:
        check = generate.verify_task(spec, task)
        task["meta"]["solvable"] = check["solvable"]
        if not check["solvable"]:
            raise AgentRLError(f"生成器造出了不可解的任务：{task['id']}")
        verified.append(task)
    payload = {
        "env_id": spec.env_id,
        "count": len(verified),
        "difficulty_histogram": generate.difficulty_histogram(verified),
        "tasks": verified,
    }
    if args.out:
        dump_json(args.out, {"spec": args.spec, "tasks": verified})
    if args.json:
        _print(payload)
    else:
        print(f"{spec.env_id}  生成 {len(verified)} 道题  seed={args.seed}")
        for distance, count in payload["difficulty_histogram"].items():
            print(f"  {distance:2d} 步  {count} 道")
        if args.out:
            print(f"  已写入 {args.out}")
    return 0


def _task_from_job(job: dict, spec: EnvSpec) -> dict | None:
    if job.get("initial_state") and job.get("goal"):
        return {
            "id": job.get("task_id") or "adhoc",
            "initial_state": job["initial_state"],
            "goal": job["goal"],
            "budget": job.get("budget") or spec.default_budget,
        }
    return None


def _modeled_actions(spec: EnvSpec, state: dict) -> list[str]:
    from .state import state_key

    edges = spec.transitions.get(state_key(state), {})
    return [action for action in spec.action_names if action in edges]


def run_episode_job(job: dict) -> dict:
    """跑一局。这是 ``_episode`` 子进程的实体，也可以直接 import 用于测试。"""
    spec = EnvSpec.from_path(job["spec"])
    task = _task_from_job(job, spec)
    env = Env(
        spec,
        task_id=job.get("task_id"),
        variant=job.get("variant"),
        initial_state=job.get("initial_state") if task is None else None,
        task=task,
    )
    policy_name = job.get("policy", "random")
    rng = random.Random(job.get("seed", 0))
    actions = [part for part in (job.get("actions") or "").split(",") if part]
    position = 0
    error = None
    while not env.done:
        try:
            if policy_name == "random-modeled":
                choices = _modeled_actions(spec, env.state) or spec.action_names
                action = rng.choice(choices)
            elif policy_name.startswith("scripted"):
                action = actions[min(position, len(actions) - 1)] if actions else spec.action_names[0]
                position += 1
            else:
                choices = _modeled_actions(spec, env.state) or spec.action_names
                action = rng.choice(choices)
            env.step(action)
        except Exception as exc:  # 未建模转移、动作失败等：记下来，别让整批挂掉
            error = f"{type(exc).__name__}: {exc}"
            break
    trajectory = env.trajectory()
    trajectory.update(
        {
            "episode_id": job.get("episode_id"),
            "seed": job.get("seed"),
            "policy": policy_name,
            "error": error,
            "difficulty": (job.get("meta") or {}).get("distance"),
        }
    )
    return trajectory


def cmd_episode(args: argparse.Namespace) -> int:
    job = {
        "episode_id": "cli",
        "spec": args.spec,
        "task_id": args.task,
        "variant": args.variant,
        "policy": args.policy,
        "actions": args.actions,
        "seed": args.seed if args.seed is not None else int(time.time()) % 100000,
    }
    if args.task:
        spec = _load_spec(args.spec)
        task = spec.task(args.task) or {}
        job["meta"] = task.get("meta")
    trajectory = run_episode_job(job)
    if args.out:
        dump_json(args.out, trajectory)
    _print(trajectory)
    return 0 if trajectory.get("success") else 1


def cmd_bench(args: argparse.Namespace) -> int:
    spec = _load_spec(args.spec)
    tasks = generate.sample_tasks(spec, args.n, seed=args.seed, slack=max(1, args.slack))
    jobs = pool.make_jobs(tasks, args.spec, policy=args.policy, base_seed=args.seed)
    for job, task in zip(jobs, tasks):
        job["meta"] = task.get("meta")
    report = pool.run_batch(jobs, workers=args.workers, timeout=args.timeout)
    payload = {
        "env_id": spec.env_id,
        "n": args.n,
        "workers": args.workers,
        "policy": args.policy,
        "episodes": report["episodes"],
        "successes": report["successes"],
        "success_rate": report["success_rate"],
        "errors": report["errors"],
        "wall_seconds": report["wall_seconds"],
        "episodes_per_minute": report["episodes_per_minute"],
        "mean_duration_ms": report["mean_duration_ms"],
    }
    if args.out:
        dump_json(args.out, {"summary": payload, "results": report["results"]})
    if args.json:
        _print(payload)
    else:
        print(
            f"{spec.env_id}  {report['episodes']} 局 / {report['wall_seconds']}s @ {args.workers} 并发"
            f"  = {report['episodes_per_minute']} 局/分钟"
        )
        print(f"  成功率 {report['success_rate']:.0%}  错误 {report['errors']}  平均 {report['mean_duration_ms']}ms")
    return 0


def cmd_record(args: argparse.Namespace) -> int:
    _ensure_import_path()
    spec = _load_spec(args.spec)
    factory = import_string(args.driver)
    kwargs = json.loads(args.driver_args) if args.driver_args else {}
    backend = factory(**kwargs)
    recorder = RecordDriver(backend, args.out, env_id=spec.env_id, spec_digest=spec.digest())
    actions = [part for part in args.actions.split(",") if part]
    recorder.reset(dict(spec.variants[args.variant or spec.variant_names[0]]))
    for action in actions:
        response = recorder.act(action)
        print(f"  {action} -> accepted={response.get('accepted')} state={json.dumps(response.get('state'), ensure_ascii=False)}")
    recorder.close()
    print(f"已录制 {len(actions)} 条到 {args.out}")
    return 0


def cmd_internal_episode(args: argparse.Namespace) -> int:
    job = load_json(args.job)
    result = run_episode_job(job)
    dump_json(args.out, result)
    return 0


# --------------------------------------------------------------------- 入口


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="agentrl", description="面向智能体训练的环境虚拟化框架")
    sub = parser.add_subparsers(dest="command", required=True)

    validate = sub.add_parser("validate", help="校验 spec 并打印覆盖率")
    validate.add_argument("spec")
    validate.add_argument("--json", action="store_true")
    validate.set_defaults(func=cmd_validate)

    summary = sub.add_parser("summary", help="同 validate")
    summary.add_argument("spec")
    summary.add_argument("--json", action="store_true")
    summary.set_defaults(func=cmd_summary)

    replay = sub.add_parser("replay", help="用 cassette 测虚拟环境的一致率")
    replay.add_argument("spec")
    replay.add_argument("cassette")
    replay.add_argument("--json", action="store_true")
    replay.add_argument("--save", default=None)
    replay.add_argument("--loose", action="store_true", help="不要求 cassette 与预期起点一致")
    replay.add_argument("--allow-mismatch", action="store_true", help="有差异也返回 0")
    replay.set_defaults(func=cmd_replay)

    diff = sub.add_parser("diff", help="比两条轨迹（真实 vs 虚拟）")
    diff.add_argument("reference")
    diff.add_argument("candidate")
    diff.add_argument("--fields", default=None, help="逗号分隔的字段名，缺省比全部")
    diff.add_argument("--allow-mismatch", action="store_true")
    diff.set_defaults(func=cmd_diff)

    generate_parser = sub.add_parser("generate", help="基于转移图造题")
    generate_parser.add_argument("spec")
    generate_parser.add_argument("--n", type=int, default=20)
    generate_parser.add_argument("--seed", type=int, default=0)
    generate_parser.add_argument("--goal", default=None, help="goal 谓词 JSON")
    generate_parser.add_argument("--slack", type=int, default=1)
    generate_parser.add_argument("--min-distance", type=int, default=None)
    generate_parser.add_argument("--max-distance", type=int, default=None)
    generate_parser.add_argument("--out", default=None)
    generate_parser.add_argument("--json", action="store_true")
    generate_parser.set_defaults(func=cmd_generate)

    episode = sub.add_parser("episode", help="跑一局")
    episode.add_argument("spec")
    episode.add_argument("--task", default=None)
    episode.add_argument("--variant", default=None)
    episode.add_argument("--policy", default="random-modeled")
    episode.add_argument("--actions", default=None)
    episode.add_argument("--seed", type=int, default=None)
    episode.add_argument("--out", default=None)
    episode.set_defaults(func=cmd_episode)

    bench = sub.add_parser("bench", help="并行跑一批并量吞吐")
    bench.add_argument("spec")
    bench.add_argument("--n", type=int, default=8)
    bench.add_argument("--workers", type=int, default=4)
    bench.add_argument("--seed", type=int, default=0)
    bench.add_argument("--slack", type=int, default=1)
    bench.add_argument("--policy", default="random-modeled")
    bench.add_argument("--timeout", type=float, default=180.0)
    bench.add_argument("--out", default=None)
    bench.add_argument("--json", action="store_true")
    bench.set_defaults(func=cmd_bench)

    record = sub.add_parser("record", help="对真实环境录制 cassette")
    record.add_argument("spec")
    record.add_argument("--out", required=True)
    record.add_argument("--driver", required=True, help="模块:类名")
    record.add_argument("--driver-args", default=None, help="构造参数 JSON")
    record.add_argument("--variant", default=None)
    record.add_argument("--actions", required=True, help="逗号分隔的动作序列")
    record.set_defaults(func=cmd_record)

    internal = sub.add_parser("_episode", help="内部：子进程跑一局")
    internal.add_argument("--job", required=True)
    internal.add_argument("--out", required=True)
    internal.set_defaults(func=cmd_internal_episode)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return int(args.func(args) or 0)
    except AgentRLError as error:
        print(f"agentrl: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
