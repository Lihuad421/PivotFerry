"""Command-line surface. No implicit downloads or writes when printing help."""

from __future__ import annotations

import argparse
import json
from contextlib import closing
from dataclasses import asdict
from pathlib import Path

from .config import Network, Schedule, bounded_int


def parser() -> argparse.ArgumentParser:
    root = argparse.ArgumentParser(
        prog="pivotferry", description="Action flows for the PushT benchmark"
    )
    root.add_argument("--threads", type=int, default=1, help="intra-op Torch CPU threads")
    cmd = root.add_subparsers(dest="command", required=True)
    cmd.add_parser("audit", help="verify evidence without replaying physics").add_argument(
        "folder", type=Path
    )
    demo = cmd.add_parser("demo", help="open a recorded switch trial without a checkpoint")
    demo.add_argument("--out", type=Path, default=Path("demo.html"))
    download = cmd.add_parser("data", help="fetch and verify the official PushT training replay")
    download.add_argument("--cache", type=Path, default=Path(".data"))
    train = cmd.add_parser("train", help="fit a policy and checkpoint EMA weights")
    train.add_argument("--input", type=Path, default=Path(".data/pusht.zip"))
    train.add_argument("--out", type=Path, required=True)
    train.add_argument("--recipe", choices=["flow", "bc", "white", "world"], default="flow")
    train.add_argument("--steps", type=int, default=20000)
    train.add_argument("--seed", type=int, default=71)
    train.add_argument("--batch", type=int, default=256)
    train.add_argument("--save-every", type=int, default=2000)
    train.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    train.add_argument("--resume", action="store_true")
    replay = cmd.add_parser(
        "replay", help="render an offline HTML comparison for one initial state"
    )
    replay.add_argument("--model", type=Path, required=True)
    replay.add_argument("--arms", nargs="+", default=["flow", "brake"])
    replay.add_argument("--seed", type=int, default=441)
    replay.add_argument("--regime", choices=["clean", "lag", "switch"], default="switch")
    replay.add_argument("--limit", type=int, default=300)
    replay.add_argument("--out", type=Path, default=Path("replay.html"))
    replay.add_argument("--trace", type=Path, help="optional machine-readable observations")
    study = cmd.add_parser("study", help="run or resume paired trials from local policy files")
    study.add_argument(
        "--models",
        type=Path,
        required=True,
        help="training root containing flow/, bc/, white/, world/",
    )
    study.add_argument("--step", type=int, default=20000)
    study.add_argument(
        "--arms",
        nargs="+",
        default=[
            "flow",
            "medoid",
            "endpoint",
            "endpoint18",
            "fixed",
            "mixed",
            "all_inverse",
            "no_monitor",
            "no_dwell",
            "brake",
        ],
    )
    study.add_argument("--regimes", nargs="+", default=["clean", "lag", "switch"])
    study.add_argument("--first", type=int, default=7300)
    study.add_argument("--count", type=int, default=128)
    study.add_argument("--limit", type=int, default=300)
    study.add_argument("--out", type=Path, required=True)
    server = cmd.add_parser("serve", help="serve stateful episodes on localhost")
    server.add_argument("--model", type=Path, required=True)
    server.add_argument("--port", type=int, default=8025)
    server.add_argument("--capacity", type=int, default=32)
    server.add_argument("--ttl", type=float, default=120.0)
    return root


def _replay(args: argparse.Namespace) -> None:
    from .artifacts import load, write_json
    from .rollout import make_env, rollout
    from .study import ARMS
    from .viewer import publish

    if not 1 <= len(args.arms) <= 2 or len(set(args.arms)) != len(args.arms):
        raise ValueError("choose one or two unique arms")
    targets = [p.resolve() for p in (args.model, args.out, args.trace) if p is not None]
    if len(set(targets)) != len(targets):
        raise ValueError("input, HTML and trace files must be distinct")
    model = load(args.model)
    runs = {}
    with closing(make_env()) as env:
        for key in args.arms:
            if key not in ARMS:
                raise ValueError(f"available controllers: {list(ARMS)}")
            family, cfg = ARMS[key]
            actual = (
                "bc"
                if model.cfg.mode == "bc"
                else "white"
                if model.cfg.correlation == 0
                else "world"
                if not model.cfg.local_frame
                else "flow"
            )
            if family != actual:
                raise ValueError(f"{key} expects {family} policy weights")
            episode, rows = rollout(env, model, cfg, args.seed, args.regime, args.limit, log=True)
            runs[key] = (episode, rows)
            print(
                f"{key}  success={episode.success}  steps={episode.steps}  "
                f"peak={episode.peak:.4f}  replans={episode.decisions}"
            )
    publish(args.out, runs)
    if args.trace:
        write_json(
            args.trace,
            {k: {"result": asdict(ep), "frames": rows} for k, (ep, rows) in runs.items()},
        )


def execute(args: argparse.Namespace) -> None:
    if args.command == "audit":
        from .audit import audit

        print(json.dumps(audit(args.folder), indent=2))
        return
    if args.command == "demo":
        from importlib.resources import files

        from .rollout import Episode
        from .viewer import publish

        body = json.loads(files("pivotferry").joinpath("recorded.json").read_text(encoding="utf8"))
        publish(
            args.out,
            {name: (Episode(**run["result"]), run["frames"]) for name, run in body.items()},
        )
        return
    if args.command == "data":
        from .data import fetch

        print(fetch(args.cache))
        return
    import torch

    bounded_int("threads", args.threads, 1, 128)
    torch.set_num_threads(args.threads)
    if args.command == "train":
        from .train import train_archive

        net = {
            "flow": Network(),
            "bc": Network(mode="bc"),
            "white": Network(correlation=0.0),
            "world": Network(local_frame=False),
        }[args.recipe]
        schedule = Schedule(
            steps=args.steps, seed=args.seed, batch=args.batch, save_every=args.save_every
        )
        train_archive(args.input, args.out, net, schedule, args.device, args.resume)
    elif args.command == "replay":
        _replay(args)
    elif args.command == "study":
        from .study import study

        files = {
            key: args.models / key / f"policy-{args.step:06d}.safetensors"
            for key in ["bc", "flow", "world", "white"]
        }
        result = study(files, args.out, args.arms, args.regimes, args.first, args.count, args.limit)
        for regime, scores in result["results"].items():
            print(regime, json.dumps({k: v["success"] for k, v in scores["arms"].items()}))
    elif args.command == "serve":
        import uvicorn

        from .api import app_for
        from .artifacts import load
        from .planner import Control
        from .session import Sessions

        bounded_int("port", args.port, 1, 65535)
        policy = load(args.model)
        app = app_for(Sessions(policy, Control(), capacity=args.capacity, ttl=args.ttl))
        uvicorn.run(app, host="127.0.0.1", port=args.port, access_log=False)


def main(argv: list[str] | None = None) -> None:
    root = parser()
    args = root.parse_args(argv)
    try:
        execute(args)
    except (ValueError, FileNotFoundError, FileExistsError, ModuleNotFoundError) as err:
        root.error(str(err))
