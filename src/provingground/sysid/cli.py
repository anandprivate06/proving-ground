"""``pg sysid`` commands (ADR-0023): ``synth``, ``fit``, ``verify`` and ``sign``."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path
from typing import Any

from provingground.sysid.config import SysidConfig, parse_config, read_config
from provingground.sysid.log import read_actuator_log
from provingground.sysid.report import (
    SuiteRanges,
    build_report,
    load_report,
    sign_report,
    verify_report,
)
from provingground.sysid.synthetic import MAX_SPEC_BYTES, render
from provingground.trust._codec import strict_json


def _write(path: str | None, data: bytes) -> None:
    if path in (None, "-"):
        sys.stdout.buffer.write(data)
        sys.stdout.flush()
    else:
        Path(path).write_bytes(data)


def _dump(doc: Any) -> bytes:
    return (json.dumps(doc, indent=2, sort_keys=True) + "\n").encode()


def cmd_synth(args: argparse.Namespace) -> int:
    with Path(args.spec).open("rb") as fh:
        raw = fh.read(MAX_SPEC_BYTES + 1)
    spec = strict_json(raw, max_bytes=MAX_SPEC_BYTES, what="synthetic spec")
    if not isinstance(spec, dict):
        raise ValueError("a synthetic spec must be a JSON object")
    data, truth = render(spec, args.format)
    _write(args.out, data)
    if args.truth:
        Path(args.truth).write_bytes(_dump(truth))
    print(
        f"wrote a synthetic {args.format} log ({len(spec['joints'])} joints, "
        f"{spec['samples']} samples each); not a real robot [VALIDATE]",
        file=sys.stderr,
    )
    return 0


def _summary(report: dict[str, Any]) -> str:
    lines = []
    for e in report["components"]:
        name = f"{e['log']}:{e['joint']}"
        fit = e["fit"]
        if not fit["available"] or not fit["physical"]:
            lines.append(f"  {name}: no physical fit ({fit['reason']})")
            continue
        p = fit["parameters"]
        err = e["errors"]
        sim = e["sim"]
        sim_txt = (
            f"; sim free-run NRMSE {sim['free_run_nrmse']}"
            if sim["free_run_nrmse"] is not None
            else ""
        )
        # Re-review of #72: friction is null when it is not identifiable (see the notes).
        fr = p.get("friction")
        friction = "null (see notes)" if fr is None else f"{fr['value']} {fr['ci']}"
        lines.append(
            f"  {name}: strength {p['strength']['value']} {p['strength']['ci']}, friction "
            f"{friction}, delay {p['delay']['value']} s "
            f"{p['delay']['ci']}; free-run NRMSE {err['free_run_nrmse']}{sim_txt}"
        )
    for r in report["randomisation"]:
        lines.append(f"  range {r['id']} ({r['parameter']}, {r['scale']}): {r['status']}")
    return "\n".join(lines)


def cmd_fit(args: argparse.Namespace) -> int:
    config: SysidConfig
    if args.config:
        config, raw = read_config(args.config)
        config_sha: str | None = hashlib.sha256(raw).hexdigest()
    else:
        config, config_sha = parse_config(None), None
    logs = [read_actuator_log(p) for p in args.logs]
    embodiment = None
    if args.embodiment:
        from provingground.embodiment import load_embodiment

        emb = load_embodiment(args.embodiment)
        embodiment = {
            "name": emb.name,
            "version": emb.version,
            "sha256": emb.sha256,
            "document": emb.document,
        }
    suite = SuiteRanges.load(args.suite) if args.suite else None
    report = build_report(
        logs,
        config,
        config_sha256=config_sha,
        embodiment=embodiment,
        suite=suite,
        created_at=args.created_at,
    )
    _write(args.out, _dump(report))
    print(
        f"system-ID report ({report['summary']['fitted']}/{report['summary']['joints']} joints "
        f"fitted; digest {report['digest']}); evidence, not certification [VALIDATE]",
        file=sys.stderr,
    )
    print(_summary(report), file=sys.stderr)
    return 0


def cmd_verify(args: argparse.Namespace) -> int:
    report = load_report(args.path)
    pem = Path(args.public_key).read_bytes() if args.public_key else None
    print(f"{args.path}: {verify_report(report, pem)}")
    return 0


def cmd_sign(args: argparse.Namespace) -> int:
    report = load_report(args.path)
    password = None
    if args.password_env:
        value = os.environ.get(args.password_env)
        if value is None:
            raise ValueError(f"environment variable {args.password_env} is not set")
        password = value.encode()
    signed = sign_report(
        report,
        Path(args.key).read_bytes(),
        key_id=args.key_id,
        verify_url=args.verify_url,
        password=password,
    )
    out = args.out or str(Path(args.path).with_suffix(".signed.json"))
    Path(out).write_bytes(_dump(signed))
    print(f"wrote {out} (self-signed, self-assessed)", file=sys.stderr)
    return 0


def add_sysid_commands(sub: Any) -> None:
    sy = sub.add_parser("sysid", help="system-ID calibration score from actuator logs (ADR-0023)")
    sy_sub = sy.add_subparsers(dest="sysid_cmd", required=True)
    syn = sy_sub.add_parser(
        "synth", help="write a synthetic actuator log with a known ground truth (demo, tests)"
    )
    syn.add_argument(
        "spec", type=Path, help="synthetic spec (schema/sysid-synthetic.v0.schema.json)"
    )
    syn.add_argument("--out", required=True, help="log path, or - for stdout")
    syn.add_argument("--format", choices=["jsonl", "csv"], default="jsonl")
    syn.add_argument("--truth", help="also write the ground truth (JSON) here")
    syn.set_defaults(func=cmd_synth)
    fit = sy_sub.add_parser(
        "fit", help="fit friction, delay and strength per joint and write a system-ID report"
    )
    fit.add_argument("logs", nargs="+", type=Path, help="actuator logs (.jsonl, .ndjson or .csv)")
    fit.add_argument("--config", type=Path, help="fit config (schema/sysid-config.v0.schema.json)")
    fit.add_argument("--embodiment", type=Path, help="embodiment manifest: check log components")
    fit.add_argument("--suite", help="suite name or file for `suite_ref` ranges")
    fit.add_argument("--out", default="sysid-report.json", help="report path, or - for stdout")
    fit.add_argument(
        "--created-at",
        metavar="TIMESTAMP",
        help="record this RFC 3339 time in the report (omitted by default: reproducible)",
    )
    fit.set_defaults(func=cmd_fit)
    ver = sy_sub.add_parser("verify", help="check a report's schema, digest and signature")
    ver.add_argument("path", type=Path)
    ver.add_argument("--public-key", type=Path, help="PEM public key (needed for signed reports)")
    ver.set_defaults(func=cmd_verify)
    sg = sy_sub.add_parser("sign", help="self-sign a report with your own key (self-assessed)")
    sg.add_argument("path", type=Path)
    sg.add_argument("--key", required=True, help="private key PEM (P-256 EC or RSA)")
    sg.add_argument("--key-id", required=True)
    sg.add_argument("--verify-url", required=True, help="https:// URL where you publish the key")
    sg.add_argument("--password-env", metavar="NAME")
    sg.add_argument("--out", help="output path (default: <path>.signed.json)")
    sg.set_defaults(func=cmd_sign)
