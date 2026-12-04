"""``pg realtosim build|run``."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from provingground.envs.gym import MissingExtraError
from provingground.realtosim.pipeline import (
    build,
    run_manifest,
    scene_suite,
    verify_scorecard_scene,
    write_json,
)
from provingground.realtosim.safe import BundleError, read_file
from provingground.realtosim.scene import SceneAsset


def _missing_extra(exc: MissingExtraError) -> int:
    print(f"error: {exc}", file=sys.stderr)
    return 2


def cmd_build(args: argparse.Namespace) -> int:
    try:
        report = build(args.bundle, args.out, compile_check=not args.skip_compile)
    except MissingExtraError as exc:
        return _missing_extra(exc)
    v = report["verification"]
    print(
        f"scene {report['scene_hash']} -> {args.out} "
        f"(compiled={v.get('compiled')}, deterministic={v.get('deterministic')})"
    )
    return 0


def cmd_run(args: argparse.Namespace) -> int:
    try:
        return _run(args)
    except MissingExtraError as exc:
        return _missing_extra(exc)


def _run(args: argparse.Namespace) -> int:
    # Imported here: the runner pulls in the whole registry.
    from provingground.cli import _check
    from provingground.plugins import load_registry
    from provingground.runner import Runner

    if str(args.agent).startswith(("http://", "https://")):
        raise BundleError("real-to-sim runs are offline: pass a local agent file, not a URL")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    scene_dir = out / "scene"
    build(args.bundle, scene_dir)
    scene = SceneAsset.load(scene_dir)
    suite, suite_hash = scene_suite(
        scene,
        scene_dir,
        episodes=args.episodes,
        max_steps=args.max_steps,
        perturbations=args.perturbation or (),
        name=args.suite_name,
        ladder=args.ladder,
    )
    reg = load_registry()
    agent = reg.adapters["gymnasium-policy"](args.agent, name=None)
    try:
        sc: dict[str, Any] = Runner(
            suite,
            agent,
            suite_hash=suite_hash,
            seed=args.seed,
            registry=reg,
            scorecard_version="v1",
        ).run()
    finally:
        agent.close()
    _check(sc)
    write_json(out / "scorecard.json", sc)
    write_json(out / "run-manifest.json", run_manifest(SceneAsset.load(scene_dir), sc))
    s = sc["summary"]
    print(
        f"{sc['suite']['name']}: verdict={s['verdict']} success={s['overall_success_rate']:.3f} "
        f"critical={s['critical_violations']} scene={scene.scene_hash[:12]} -> {out}"
    )
    return 0


def cmd_verify(args: argparse.Namespace) -> int:
    doc = json.loads(
        read_file(args.scorecard.resolve().parent, args.scorecard.name, max_bytes=64 * 1024 * 1024)
    )
    print(f"ok: scene hash {verify_scorecard_scene(doc, args.scene_dir)} matches the Scorecard")
    return 0


def add_realtosim_commands(sub: Any) -> None:
    rs = sub.add_parser("realtosim", help="real-to-sim: capture bundle to scene to scored run")
    rs_sub = rs.add_subparsers(dest="realtosim_cmd", required=True)
    b = rs_sub.add_parser("build", help="build a simulation scene directory from a capture bundle")
    b.add_argument("bundle", type=Path, help="bundle directory holding capture.json")
    b.add_argument("--out", type=Path, required=True, help="scene directory to write")
    b.add_argument(
        "--skip-compile", action="store_true", help="do not compile or check determinism"
    )
    b.set_defaults(func=cmd_build)
    r = rs_sub.add_parser("run", help="build the scene and run the pick-and-place task in it")
    r.add_argument("bundle", type=Path)
    r.add_argument("--agent", required=True, help="local agent file (act(obs); optional reset)")
    r.add_argument("--out", type=Path, default=Path("realtosim-run"), help="output directory")
    r.add_argument("--episodes", type=int, default=3, help="episodes per scenario (default 3)")
    r.add_argument("--max-steps", type=int, default=300, help="steps per episode (default 300)")
    r.add_argument("--seed", type=int, default=0)
    r.add_argument(
        "--perturbation",
        action="append",
        metavar="NAME",
        help="also run a scenario with this scene perturbation (repeatable)",
    )
    r.add_argument(
        "--suite-name",
        metavar="SLUG",
        help="suite name written into the Scorecard (lower-case letters, digits, hyphens). "
        "Default: real-to-sim-<first 12 hex of the scene hash>; the bundle name is never used",
    )
    r.add_argument(
        "--ladder",
        action="store_true",
        help="attach the scene's lighting/friction perturbations (S1) and clutter placement "
        "(S4) to a domain-shift ladder (suite v1.1); the level is hidden from the agent",
    )
    r.set_defaults(func=cmd_run)
    v = rs_sub.add_parser(
        "verify", help="check that a Scorecard's scene hash matches a built scene directory"
    )
    v.add_argument("scorecard", type=Path)
    v.add_argument("scene_dir", type=Path)
    v.set_defaults(func=cmd_verify)
