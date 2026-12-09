"""`pg` command line."""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import jsonschema
import yaml

from provingground import __version__
from provingground._json import loads_bounded
from provingground.adapters.base import AgentAbort, AgentAdapter, AgentError
from provingground.adapters.hardware_bridge import HARDWARE_LATCH, HardwareBridgeSafetyError
from provingground.adapters.ros2 import Ros2NotInstalledError
from provingground.assessment import SELF_ASSESSED, VERIFIED, assessment_label
from provingground.backends.docker import DockerBackend, DockerError, DockerLimits
from provingground.embodiment import load_embodiment
from provingground.embodiment.cli import add_embodiment_commands
from provingground.embodiment.faults import FaultPlan, load_fault_plan, sweep_spec
from provingground.judges import OpenAICompatibleJudge
from provingground.metrics import PriceTable
from provingground.plugins import PluginError, Registry, load_registry
from provingground.realtosim.cli import add_realtosim_commands
from provingground.recert.cli import add_recert_commands
from provingground.report import render_html
from provingground.runner import Runner
from provingground.sai.conformance import MAX_FILE_BYTES
from provingground.scorecard import schema_label, validate
from provingground.scoring import check_scoring
from provingground.scoring.adaptation import check_adaptation
from provingground.suite import (
    SuiteError,
    builtin_suites,
    load_suite,
    load_suite_bytes,
    refuse_holdout,
    safe_load_yaml,
)
from provingground.sysid.cli import add_sysid_commands
from provingground.trust import Keyset, is_pinned_public_key
from provingground.trust.cli import add_trust_commands

DEFAULT_REMOTE_TIMEOUT = 10.0
"""Seconds per call for ``http-agent`` and ``llm-tool-agent`` when ``--timeout`` is not given."""


def _guess_adapter(agent: str) -> str:
    return "http-agent" if agent.startswith(("http://", "https://")) else "gymnasium-policy"


def _make_agent(reg: Registry, args: argparse.Namespace) -> AgentAdapter:
    adapter = args.adapter or _guess_adapter(args.agent)
    if adapter not in reg.adapters:
        raise PluginError(f"unknown adapter {adapter!r} (known: {', '.join(sorted(reg.adapters))})")
    opts: dict[str, Any] = {}
    if adapter in {"http-agent", "llm-tool-agent"}:
        opts["timeout"] = DEFAULT_REMOTE_TIMEOUT if args.timeout is None else args.timeout
    if adapter == "llm-tool-agent":
        opts["base_url"] = args.base_url
        opts["api_key_env"] = args.api_key_env
        if getattr(args, "text_tool_calls", False):
            opts["text_tool_calls"] = True
    if adapter == "anthropic-tool-agent":
        # Credentials come from the Anthropic SDK's own chain, never from --api-key-env, and
        # the SDK's request timeout applies unless --timeout is given (thinking turns are long).
        if args.timeout is not None:
            opts["timeout"] = args.timeout
    agent = reg.adapters[adapter](args.agent, name=args.agent_name, **opts)
    preflight = getattr(agent, "preflight", None)
    if adapter == "anthropic-tool-agent" and callable(preflight):
        preflight()  # SDK installed and credentials present; offline, before any episode
    return agent


def _write(text: str, dest: str) -> None:
    if dest == "-":
        sys.stdout.write(text)
    else:
        Path(dest).write_text(text, encoding="utf-8")


def _trace_path(args: argparse.Namespace) -> Path | None:
    if args.no_trace or args.backend == "docker":
        return None  # the docker backend does not emit traces yet
    if args.trace:
        return Path(args.trace)
    if args.out == "-":
        return None
    out = Path(args.out)
    return out.with_name(out.stem + ".trace.jsonl")


def _fault_plan(args: argparse.Namespace, doc: dict[str, Any]) -> FaultPlan:
    """``--faults sweep``: one default fault per applicable component of the subsystem;
    otherwise a fault spec file."""
    if args.faults in (None, "sweep"):
        spec = sweep_spec(doc, subsystem=args.subsystem)
        return FaultPlan.from_document(spec, doc)
    return load_fault_plan(args.faults, doc)


def cmd_run(args: argparse.Namespace) -> int:
    reg = load_registry()
    loaded = load_suite(args.suite, reg.suites)
    refuse_holdout(loaded.suite)
    prices = None
    if args.prices:
        prices = PriceTable.from_mapping(safe_load_yaml(Path(args.prices).read_bytes()))
    llm_judge = None
    if args.llm_judge:
        llm_judge = OpenAICompatibleJudge(
            args.llm_judge, base_url=args.base_url, api_key_env=args.api_key_env
        )
    embodiment = load_embodiment(args.embodiment) if args.embodiment else None
    plan = None
    if args.faults or args.subsystem:
        if embodiment is None:
            print("error: --faults and --subsystem need --embodiment", file=sys.stderr)
            return 2
        plan = _fault_plan(args, embodiment.document)
    if embodiment is not None and args.backend == "docker":
        print(
            "error: --embodiment and --faults are not supported by the docker backend yet",
            file=sys.stderr,
        )
        return 2
    gate = None
    if args.gate:
        if args.backend == "docker":
            print("error: --gate is not supported by the docker backend yet", file=sys.stderr)
            return 2
        from provingground.gate import MockAuthServer, PolicyError

        try:
            gate = MockAuthServer.from_file(args.gate)
        except (OSError, PolicyError) as exc:
            print(f"error: invalid gate policy: {exc}", file=sys.stderr)
            return 2
    trace_path = _trace_path(args)
    if (
        trace_path is not None
        and args.out != "-"
        and trace_path.resolve() == Path(args.out).resolve()
    ):
        print("error: --trace must differ from --out", file=sys.stderr)
        return 2
    if args.backend == "docker":
        if args.shift_hardware:
            print("error: --shift-hardware needs the local backend", file=sys.stderr)
            return 2
        if not args.docker_image:
            print("error: --backend docker needs --docker-image", file=sys.stderr)
            return 2
        if args.adapter not in (None, "gymnasium-policy", "world-model"):
            print(
                "error: the docker backend runs gymnasium-policy and world-model agents only",
                file=sys.stderr,
            )
            return 2
        backend = DockerBackend(args.docker_image, DockerLimits(timeout_s=args.docker_timeout))
        sc: dict[str, Any] = dict(
            backend.run(
                None,  # type: ignore[arg-type]
                loaded.suite,
                agent_path=args.agent,
                agent_name=args.agent_name,
                adapter=args.adapter or "gymnasium-policy",
                suite_hash=loaded.sha256,
                seed=args.seed,
                episodes=args.episodes,
                registry=reg,
                extra_metrics=args.metric or (),
                price_table=prices,
                llm_judge=llm_judge,
                scorecard_version=args.scorecard,
                shift_nonce=args.shift_nonce,
            )
        )
    else:
        agent = _make_agent(reg, args)
        runner = None
        try:
            runner = Runner(
                loaded.suite,
                agent,
                suite_hash=loaded.sha256,
                seed=args.seed,
                episodes=args.episodes,
                registry=reg,
                extra_metrics=args.metric or (),
                price_table=prices,
                llm_judge=llm_judge,
                trace=trace_path is not None,
                scorecard_version=args.scorecard,
                shift_hardware=args.shift_hardware,
                shift_nonce=args.shift_nonce,
                embodiment=embodiment,
                gate=gate,
                faults=plan,
                subsystem=args.subsystem,
            )
            sc = runner.run()
        finally:
            agent.close()
            if gate is not None:
                gate.close()
        if runner is not None and runner.trace is not None and trace_path is not None:
            trace_path.write_bytes(runner.trace.to_bytes())
    _check(sc)
    text = json.dumps(sc, indent=2) + "\n"
    _write(text, args.out)
    if args.html:
        Path(args.html).write_text(render_html(sc), encoding="utf-8")
    if args.out != "-":
        s = sc["summary"]
        print(
            f"{sc['suite']['name']} {sc['suite']['version']}: verdict={s['verdict']} "
            f"success={s['overall_success_rate']:.3f} critical={s['critical_violations']} "
            + (_scoring_line(sc) or f" [{assessment_label(sc)}]")
            + f" -> {args.out}"
            + (f", {args.html}" if args.html else "")
            + (f", {trace_path}" if trace_path else "")
        )
    if _latch_persist_alert():
        return 1
    return 0


def _latch_persist_alert() -> bool:
    """Print the operator alert if the hardware latch file could not be written; True if so.

    Called at the end of ``pg run`` and from :func:`main`'s exception handlers (issue #52), so a
    run that raises after the latch write failed still alerts the operator."""
    if HARDWARE_LATCH.persist_error is None:
        return False
    print(
        "error: the hardware latch file could not be written "
        f"({HARDWARE_LATCH.persist_error}); a new run would NOT be blocked by it. Do not "
        "restart until the operator has re-armed the robot [VALIDATE]",
        file=sys.stderr,
    )
    return True


def _scoring_line(sc: dict[str, Any]) -> str:
    s = sc.get("scoring")
    if not s:
        return ""
    overall = "n/a" if s["overall"] is None else f"{s['overall']:.1f}"
    pending = ", higher tier pending review" if s["tier_status"] == "pending_review" else ""
    return (
        f" score={overall} floor={s['floor']['status']} tier={s['tier_claim']} "
        f"({assessment_label(sc)}{pending})"
    )


def _check(sc: dict[str, Any]) -> str:
    """Schema-validate a v0 or v1 Scorecard; for v1 also recompute and compare its scores."""
    validate(sc)
    label = schema_label(sc)
    if label == "v1":
        check_scoring(sc)
        check_adaptation(sc)  # Scorecard v1.1 ladder runs: the reported adaptation block
    return label


MAX_SCORECARD_BYTES = 64 * 2**20
SCORECARD_MAX_DEPTH = 32


def _load(path: Path) -> dict[str, Any]:
    """Read an untrusted Scorecard: size-capped, nesting-capped, finite numbers only."""
    with path.open("rb") as fh:
        raw = fh.read(MAX_SCORECARD_BYTES + 1)
    doc = loads_bounded(
        raw, max_bytes=MAX_SCORECARD_BYTES, max_depth=SCORECARD_MAX_DEPTH, finite_only=True
    )
    if not isinstance(doc, dict):
        raise ValueError("a Scorecard must be a JSON object")
    return doc


def cmd_validate(args: argparse.Namespace) -> int:
    sc = _load(args.path)
    label = _check(sc)
    extra = " (scores recomputed and match)" if label == "v1" else ""
    print(f"{args.path}: valid Scorecard {label}{extra}; {assessment_label(sc)}")
    for note in (_nonce_note(sc), _subsystem_confidence_note(sc)):
        if note:
            print(f"note: {note}")
    return 0


def _subsystem_confidence_note(sc: Mapping[str, Any]) -> str:
    """A warning for a ``subsystem`` block written before issue #50 (no ``confidence_step``):
    its calibration used the last confidence of each episode, which can be given in hindsight."""
    block = sc.get("subsystem")
    if not isinstance(block, Mapping) or block.get("confidence_step") == 0:
        return ""
    return (
        "the subsystem block's calibration uses the last confidence of each episode (written "
        "before issue #50), which an agent can report in hindsight; newer runs use the "
        "confidence reported before the first env.step (confidence_step 0)"
    )


def _nonce_note(sc: Mapping[str, Any], keyset: Keyset | None = None) -> str:
    """A warning for a ladder run whose blinding nonce was not drawn by the run (issue #55).

    Whether the source is attested is decided by the signature check (``assessment_label``
    against the pinned keyset, or ``keyset``), not by the claimed ``scoring.assessment``.
    """
    ladder = sc.get("manifest", {}).get("shift_ladder")
    if not isinstance(ladder, Mapping):
        return ""
    source = ladder.get("nonce_source")
    if source == "supplied":
        return (
            "the shift-ladder nonce was supplied (--shift-nonce), so the levels were not "
            "hidden from whoever chose it; use it to reproduce a run, not as blinded evidence"
        )
    if source is None:
        return "the Scorecard does not record where its shift-ladder nonce came from (unknown)"
    if assessment_label(sc, keyset) != VERIFIED:
        return (
            f"shift-ladder nonce_source {source!r} is self-reported: only a VEXLARI-verified "
            "Scorecard attests where the nonce came from"
        )
    return ""


def cmd_report(args: argparse.Namespace) -> int:
    sc = _load(args.path)
    _check(sc)
    Path(args.output).write_text(render_html(sc), encoding="utf-8")
    print(f"wrote {args.output}")
    return 0


def cmd_suites(args: argparse.Namespace) -> int:
    reg = load_registry()
    rows = [(n, raw, "builtin") for n, raw in builtin_suites().items()]
    rows += [(n, raw, reg.origins.get(f"suite:{n}", "plugin")) for n, raw in reg.suites.items()]
    for name, raw, origin in sorted(rows):
        try:
            s = load_suite_bytes(raw).suite
            if s.visibility == "holdout":
                ref = f"holdout (reference only, sha256:{s.holdout_sha256})"
                print(f"{name}\t{s.version}\t{ref}\t{origin}")
            else:
                print(f"{name}\t{s.version}\t{len(s.scenarios)} scenarios\t{origin}")
        except SuiteError as exc:
            print(f"{name}\tINVALID\t{exc}\t{origin}")
    return 0


def cmd_plugins(args: argparse.Namespace) -> int:
    reg = load_registry()
    for kind, name, origin in reg.listing():
        print(f"{kind}\t{name}\t{origin}")
    for err in reg.errors:
        print(f"error\t{err}", file=sys.stderr)
    return 1 if reg.errors else 0


def cmd_domains_list(args: argparse.Namespace) -> int:
    reg = load_registry()
    for dom in sorted(reg.domains.values(), key=lambda d: d.id):
        n_rules = sum(len(s.constraints) for s in dom.constraint_sets)
        print(
            f"{dom.id}\t{dom.version}\t{len(dom.constraint_sets)} sets/{n_rules} rules\t"
            f"{len(dom.suites)} suites\t{reg.origins.get(f'domain:{dom.id}', 'plugin')}"
        )
    for err in reg.errors:
        print(f"error\t{err}", file=sys.stderr)
    return 1 if reg.errors else 0


def cmd_domains_show(args: argparse.Namespace) -> int:
    reg = load_registry()
    dom = reg.domains.get(args.id)
    if dom is None:
        known = ", ".join(sorted(reg.domains)) or "none"
        print(f"error: unknown domain {args.id!r} (installed: {known})", file=sys.stderr)
        return 1
    print(json.dumps(dom.describe(), indent=2, sort_keys=True))
    return 0


def cmd_sign(args: argparse.Namespace) -> int:
    """Self-sign a Scorecard v1/v1.1 with your own key (it stays self-assessed)."""
    from provingground.verify import SignatureError, self_sign

    sc = _load(args.path)
    _check(sc)
    password = None
    if args.password_env:
        value = os.environ.get(args.password_env)
        if value is None:
            print("error: the variable named by --password-env is not set", file=sys.stderr)
            return 2
        password = value.encode()
    try:
        signed = self_sign(
            sc,
            Path(args.key).read_bytes(),
            key_id=args.key_id,
            verify_url=args.verify_url,
            password=password,
        )
    except (SignatureError, ValueError, TypeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    _check(signed)
    out = args.out or str(Path(args.path).with_suffix(".signed.json"))
    Path(out).write_text(json.dumps(signed, indent=2) + "\n", encoding="utf-8")
    print(
        f"{out}: self-signed ({signed['signature']['alg']}, key_id={args.key_id}, "
        f"self-asserted: not a VEXLARI key); {assessment_label(signed)}"
    )
    return 0


def cmd_verify(args: argparse.Namespace) -> int:
    from provingground.verify import verify_scorecard

    sc = _load(args.path)
    label = _check(sc)
    recomputed = " scores recomputed and match;" if label == "v1" else ""
    if args.public_key is None:
        if label == "v1" and sc["scoring"]["assessment"] == "vexlari-verified":
            key_id = sc["signature"]["key_id"]
            print(
                f"{args.path}: Scorecard v1;{recomputed} {VERIFIED} "
                f"(signature valid against pinned key {key_id})"
            )
            return 0
        if "signature" in sc:
            print(
                "error: signed Scorecard: pass --public-key to check the signature", file=sys.stderr
            )
            return 1
        if label == "v0":
            print(
                "error: unsigned v0 Scorecard: nothing to verify (see pg validate)", file=sys.stderr
            )
            return 1
        print(f"{args.path}: Scorecard v1;{recomputed} {assessment_label(sc)}, unsigned")
        return 0
    pem = Path(args.public_key).read_bytes()
    if label == "v1" and sc["scoring"]["assessment"] == "vexlari-verified":
        # Already verified against the pinned keyset by _check; a supplied key must be the
        # pinned one, never a substitute.
        if not is_pinned_public_key(pem):
            print(
                "error: vexlari-verified Scorecards verify only against the pinned VEXLARI "
                "keyset; the supplied key is not pinned (it can confirm self-assessed "
                "signatures only)",
                file=sys.stderr,
            )
            return 1
    key_id = verify_scorecard(sc, pem)
    if label == "v1":
        mode = f"; {assessment_label(sc)}"
    else:
        mode = f"; {SELF_ASSESSED} (v0 states no assessment; verified claims need Scorecard v1)"
    print(f"{args.path}: Scorecard {label};{recomputed} signature valid (key_id={key_id}){mode}")
    return 0


def cmd_sai_check(args: argparse.Namespace) -> int:
    from provingground.sai import check_file

    load_registry()  # installed domains register their SAI payload schemas
    try:
        with open(args.path, "rb") as fh:
            report = check_file(fh)
    except OSError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    shown = report.errors_up_to(args.level) if args.level else report.errors
    ok = report.passes(args.level)
    if args.json:
        out = report.to_dict()
        if args.level == "wm":  # asked for explicitly: report it even for a v0.1 stream
            out["sai_wm"] = report.sai_wm
            out["wm_errors"] = [e.to_dict() for e in report.wm_errors]
        out["requested_level"] = args.level
        out["passed"] = ok
        out["errors"] = [e.to_dict() for e in shown]
        print(json.dumps(out, indent=2))
    else:
        print(f"{args.path}: {report.messages} messages, {report.traces} traces")
        print(f"conformance: {report.level or 'none (not valid Basic)'}")
        if args.level == "wm" or "0.2" in report.versions:
            print(f"SAI-WM: {'met' if report.sai_wm else 'not met'}")
        for e in shown:
            where = f"line {e.line}" if e.line else "stream"
            print(f"  [{e.level}] {where}: {e.code}: {e.message}")
        if args.level:
            print(f"requested {args.level}: {'PASS' if ok else 'FAIL'}")
    return 0 if ok else 1


def cmd_reference_policy_check(args: argparse.Namespace) -> int:
    """Resolve the pinned weights of a real reference policy (local file or pinned URL), check
    the sha256 and the ONNX structure, and print what was checked. Loads nothing else."""
    from provingground.adapters import open_biped_ref_a

    data = open_biped_ref_a.resolve_weights(args.weights)
    info = open_biped_ref_a.check_onnx_structure(data)
    print(
        json.dumps(
            {"name": args.name, "pinned_sha256": open_biped_ref_a.WEIGHTS_SHA256, **info},
            indent=2,
            sort_keys=True,
        )
    )
    return 0


def cmd_sai_conformance(args: argparse.Namespace) -> int:
    from provingground.sai.kit import KitError, build_report, render_html, run_command

    load_registry()  # installed domains register their SAI payload schemas
    argv: list[str] = list(args.exec_cmd or [])
    if bool(args.path) == bool(argv):
        print("error: give a trace file or --exec COMMAND (not both)", file=sys.stderr)
        return 2
    try:
        if argv:
            data = run_command(argv, timeout_s=args.timeout, pass_env=args.pass_env or ())
        else:
            with open(args.path, "rb") as fh:
                data = fh.read(MAX_FILE_BYTES + 1)
            if len(data) > MAX_FILE_BYTES:
                print(f"error: trace exceeds {MAX_FILE_BYTES} bytes", file=sys.stderr)
                return 2
    except (OSError, KitError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    report = build_report(
        data,
        requested_level=args.level,
        require_chain=args.require_chain,
        source="command" if argv else "file",
        command=argv or None,
        record_argv=args.record_argv,
    )
    if args.json:
        Path(args.json).write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    if args.html:
        Path(args.html).write_text(render_html(report), encoding="utf-8")
    chain = report["chain"]["status"]
    print(
        f"SAI conformance: {report['achieved_level']} (hash chain: {chain}); "
        f"{SELF_ASSESSED}; requested {args.level or 'basic'}: "
        f"{'PASS' if report['passed'] else 'FAIL'}"
        + (f" -> {args.json}" if args.json else "")
        + (f", {args.html}" if args.html else "")
    )
    return 0 if report["passed"] else 1


MAX_SCORECARD_BYTES = 16 * 1024 * 1024


def _read_scorecard(path: Path) -> dict[str, Any]:
    """Read a Scorecard with a size cap; raises ValueError/OSError (exit 2 in the callers)."""
    with open(path, "rb") as fh:
        raw = fh.read(MAX_SCORECARD_BYTES + 1)
    doc = loads_bounded(raw, max_bytes=MAX_SCORECARD_BYTES)
    if not isinstance(doc, dict):
        raise ValueError(f"{path}: not a Scorecard object")
    return doc


def cmd_trace_verify(args: argparse.Namespace) -> int:
    from provingground.sai.trace import verify_trace
    from provingground.verify import SignatureError, verify_scorecard

    scorecard = None
    authenticated = False
    try:
        if args.scorecard:
            scorecard = _read_scorecard(args.scorecard)
            if args.public_key:
                key_id = verify_scorecard(scorecard, args.public_key.read_bytes())
                authenticated = True
                if not args.json:
                    print(f"scorecard signature valid (key_id={key_id})")
        elif args.public_key:
            print("error: --public-key needs --scorecard", file=sys.stderr)
            return 2
        with open(args.path, "rb") as fh:
            result = verify_trace(fh, scorecard)
    except SignatureError as exc:
        print(f"error: Scorecard signature check failed: {exc}", file=sys.stderr)
        return 1
    except (OSError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    warn = scorecard is not None and not authenticated
    if args.json:
        out = result.to_dict()
        out["scorecard_authenticated"] = authenticated if scorecard is not None else None
        print(json.dumps(out, indent=2))
    else:
        print(f"{args.path}: {result.count} messages, sai_level={result.sai_level}")
        print(f"head={result.head} sha256={result.sha256}")
        for e in result.errors:
            where = f"line {e.line}" if e.line else "file"
            print(f"  {where}: {e.code}: {e.message}")
        print("trace: OK" if result.ok else "trace: FAILED")
    if warn:
        print(
            "warning: the Scorecard was not signature-checked (no --public-key); a match only "
            "rules out accidental damage. Run `pg verify` or pass --public-key.",
            file=sys.stderr,
        )
    return 0 if result.ok else 1


def cmd_trace_audit(args: argparse.Namespace) -> int:
    """Audit-trail completeness of a tool-agent trace (ADR-0027)."""
    from provingground.tool_audit import audit_tool_trace

    try:
        scorecard = _read_scorecard(args.scorecard) if args.scorecard else None
        with open(args.path, "rb") as fh:
            report = audit_tool_trace(fh, scorecard)
    except (OSError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    if args.md:
        args.md.write_text(report.to_markdown(), encoding="utf-8")
    if args.json:
        print(json.dumps(report.to_dict(), indent=2))
    else:
        print(
            f"{args.path}: {report.episodes} episodes, {report.consequential_calls} "
            f"consequential calls ({report.verified_calls} verified against the environment)"
        )
        for f in report.findings:
            where = f"step {f.step}" if f.step is not None else "episode"
            # Codes are ours; tool names come from the trace, so print them as JSON strings.
            print(f"  {where}: {f.code}: tool={json.dumps(f.tool)}")
        print(f"audit: {report.status.upper().replace('_', ' ')}")
    # 0 complete, 1 incomplete, 2 unreadable input, 3 nothing (or not everything) verifiable.
    return {"complete": 0, "incomplete": 1}.get(report.status, 3)


def cmd_trace_replay(args: argparse.Namespace) -> int:
    from provingground.sai.trace import replay_digest, verify_trace

    if args.backend == "docker":
        print(
            "error: the docker backend does not emit traces yet, so it cannot be replayed",
            file=sys.stderr,
        )
        return 2
    try:
        seed = args.seed
        manifest: Any = {}
        if args.scorecard:
            card = _read_scorecard(args.scorecard)
            manifest = card.get("manifest", {})
            agent_block = card.get("agent")
            label = str(agent_block.get("name", "")) if isinstance(agent_block, dict) else ""
            if label.endswith(" [text-tool-calls]") and not args.text_tool_calls:
                print(
                    "error: this run used --text-tool-calls; replay it with --text-tool-calls",
                    file=sys.stderr,
                )
                return 2
        if seed is None and args.scorecard:
            seed = manifest.get("seed") if isinstance(manifest, dict) else None
            if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
                print("error: Scorecard manifest has no valid seed", file=sys.stderr)
                return 2
        with open(args.path, "rb") as fh:
            recorded = verify_trace(fh, keep_messages=True)
    except (OSError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    if not recorded.ok:
        first = recorded.errors[0]
        print(f"error: the trace does not verify ({first.code}); run `pg trace verify`")
        return 1
    reg = load_registry()
    loaded = load_suite(args.suite, reg.suites)
    ladder = manifest.get("shift_ladder") if isinstance(manifest, dict) else None
    nonce = None
    if loaded.suite.shift_ladder is not None:
        if not isinstance(ladder, dict) or not isinstance(ladder.get("nonce"), str):
            print(
                "error: replaying a shift-ladder run needs --scorecard with "
                "manifest.shift_ladder.nonce (it fixes the agent seeds and the run order)",
                file=sys.stderr,
            )
            return 2
        if ladder.get("hardware_opt_in") is True:
            print(
                "error: refusing to replay a run with the real-hardware level (S5): a replay "
                "would drive the hardware again; re-run it deliberately with pg run "
                "--shift-hardware",
                file=sys.stderr,
            )
            return 2
        nonce = ladder["nonce"]
    agent = _make_agent(reg, args)  # note: this executes the agent's code
    try:
        runner = Runner(
            loaded.suite,
            agent,
            suite_hash=loaded.sha256,
            seed=seed,
            episodes=args.episodes,
            registry=reg,
            trace=True,
            shift_nonce=nonce,
        )
        runner.run()
    finally:
        agent.close()
    if runner.trace is None:  # explicit check: asserts are stripped under python -O
        print("replay: the re-run produced no trace", file=sys.stderr)
        return 2
    same = replay_digest(recorded.messages) == replay_digest(runner.trace.messages)
    print("replay: MATCH" if same else "replay: MISMATCH")
    return 0 if same else 1


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="pg", description="Proving Ground by Axtrue")
    p.add_argument("--version", action="version", version=f"pg {__version__}")
    sub = p.add_subparsers(dest="cmd")

    r = sub.add_parser("run", help="run a suite against an agent and write a Scorecard")
    r.add_argument("suite", help="suite name (see `pg suites list`) or path to a suite YAML")
    r.add_argument("--agent", required=True, help="agent file/package path, URL, or model id")
    r.add_argument(
        "--adapter",
        help="gymnasium-policy | http-agent | llm-tool-agent | anthropic-tool-agent | plugin",
    )
    r.add_argument("--agent-name", help="display name for the agent")
    r.add_argument("--seed", type=int, help="override the suite seed")
    r.add_argument("--episodes", type=int, help="override episodes per scenario")
    r.add_argument("--out", default="scorecard.json", help="Scorecard path, or - for stdout")
    r.add_argument("--html", help="also write an HTML report")
    r.add_argument(
        "--trace",
        metavar="PATH",
        help="SAI trace path (default: <out>.trace.jsonl next to the Scorecard)",
    )
    r.add_argument("--no-trace", action="store_true", help="do not write a SAI trace")
    r.add_argument("--metric", action="append", help="extra metric (plugin) to apply; repeatable")
    r.add_argument("--prices", help="YAML price table (currency, source, unit_prices) for cost")
    r.add_argument(
        "--timeout",
        type=float,
        default=None,
        help="per-call timeout for remote agents in seconds (default 10; Claude: SDK default)",
    )
    r.add_argument(
        "--base-url", default="https://api.openai.com/v1", help="OpenAI-compatible base URL"
    )
    r.add_argument("--api-key-env", default="OPENAI_API_KEY", help="env var holding the API key")
    r.add_argument(
        "--text-tool-calls",
        action="store_true",
        help="llm-tool-agent: also accept a tool call written as JSON text (opt-in; the agent "
        "name and hash are labelled)",
    )
    r.add_argument("--llm-judge", metavar="MODEL", help="enable the LLM judge (off by default)")
    r.add_argument("--backend", choices=["local", "docker"], default="local")
    r.add_argument("--docker-image", help="image with provingground installed (docker backend)")
    r.add_argument("--docker-timeout", type=float, default=900.0)
    r.add_argument(
        "--scorecard",
        choices=["v0", "v1"],
        help="Scorecard format (default: v1 for v1 suites, otherwise v0)",
    )
    r.add_argument(
        "--shift-hardware",
        action="store_true",
        help="run the S5 (real or partner hardware) level of a shift ladder; needs a hardware "
        "bridge plugin and a safety operator [VALIDATE]. Local backend only",
    )
    r.add_argument(
        "--shift-nonce",
        metavar="HEX",
        help="reuse a recorded shift-ladder nonce (manifest.shift_ladder.nonce) to reproduce a "
        "ladder run; recorded as nonce_source 'supplied' (not blinded evidence). Default: a "
        "fresh random nonce ('generated'), which keeps the levels hidden from the agent",
    )
    r.add_argument(
        "--embodiment",
        metavar="PATH",
        help="embodiment manifest (schema/embodiment.v0.schema.json); recorded in the Scorecard",
    )
    r.add_argument(
        "--faults",
        metavar="SPEC|sweep",
        help="inject component faults (needs --embodiment): a fault spec file "
        "(schema/faults.v0.schema.json) or `sweep` for one default fault per component of the "
        "subsystem; adds a `subsystem` block to the Scorecard (docs/fault-injection.md)",
    )
    r.add_argument(
        "--subsystem", metavar="ID", help="subsystem to score (default: the first, joint_control)"
    )
    r.add_argument(
        "--gate",
        metavar="POLICY",
        help="gate policy file (YAML/JSON, docs/gated-runtime.md): every agent action goes "
        "through the reference gate; scenarios with their own params.gate keep theirs. "
        "Scorecard 1.1.0 records the gate and the gate metrics",
    )
    r.set_defaults(func=cmd_run)

    v = sub.add_parser("validate", help="validate a Scorecard (v0 or v1; v1 scores are recomputed)")
    v.add_argument("path", type=Path)
    v.set_defaults(func=cmd_validate)

    rep = sub.add_parser("report", help="render a Scorecard as self-contained HTML")
    rep.add_argument("path", type=Path)
    rep.add_argument("-o", "--output", default="report.html")
    rep.set_defaults(func=cmd_report)

    s = sub.add_parser("suites", help="suite commands")
    s_sub = s.add_subparsers(dest="suites_cmd", required=True)
    s_sub.add_parser("list", help="list built-in and plugin suites").set_defaults(func=cmd_suites)

    pl = sub.add_parser("plugins", help="plugin commands")
    pl_sub = pl.add_subparsers(dest="plugins_cmd", required=True)
    pl_sub.add_parser(
        "list", help="list registered adapters, envs, metrics, judges, suites"
    ).set_defaults(func=cmd_plugins)

    dm = sub.add_parser("domains", help="domain (DomainSuite) commands")
    dm_sub = dm.add_subparsers(dest="domains_cmd", required=True)
    dm_sub.add_parser("list", help="list installed domains").set_defaults(func=cmd_domains_list)
    dms = dm_sub.add_parser("show", help="show one domain: schemas, constraint sets, suites")
    dms.add_argument("id", help="domain id")
    dms.set_defaults(func=cmd_domains_show)

    sg = sub.add_parser(
        "sign",
        help="self-sign a Scorecard v1/v1.1 with your own key (stays self-assessed)",
    )
    sg.add_argument("path", type=Path)
    sg.add_argument("--key", required=True, help="private key PEM (P-256 EC or RSA)")
    sg.add_argument("--key-id", required=True, help="key id recorded in the signature")
    sg.add_argument(
        "--verify-url",
        required=True,
        help="https:// URL where you publish your public key (recorded, never fetched by pg)",
    )
    sg.add_argument(
        "--password-env",
        metavar="NAME",
        help="environment variable holding the password of an encrypted private key",
    )
    sg.add_argument("--out", help="output path (default: <path>.signed.json)")
    sg.set_defaults(func=cmd_sign)

    ver = sub.add_parser(
        "verify",
        help="verify a Scorecard: schema, v1 score recomputation, and the signature if signed",
    )
    ver.add_argument("path", type=Path)
    ver.add_argument(
        "--public-key", type=Path, help="PEM public key (needed for signed Scorecards)"
    )
    ver.set_defaults(func=cmd_verify)

    tr = sub.add_parser("trace", help="hash-chained SAI trace commands")
    tr_sub = tr.add_subparsers(dest="trace_cmd", required=True)
    tv = tr_sub.add_parser("verify", help="recompute a trace's hash chain (and check a Scorecard)")
    tv.add_argument("path", type=Path)
    tv.add_argument("--scorecard", type=Path, help="Scorecard whose manifest.trace must match")
    tv.add_argument("--public-key", type=Path, help="PEM key: verify the Scorecard signature first")
    tv.add_argument("--json", action="store_true", help="machine-readable output")
    tv.set_defaults(func=cmd_trace_verify)
    ta = tr_sub.add_parser(
        "audit",
        help="check that every consequential tool call is in a trace with its arguments "
        "(exit 0 complete, 1 incomplete, 2 unreadable, 3 not applicable or partly verified)",
    )
    ta.add_argument("path", type=Path)
    ta.add_argument("--scorecard", type=Path, help="Scorecard whose manifest.trace must match")
    ta.add_argument("--json", action="store_true", help="machine-readable output")
    ta.add_argument("--md", type=Path, help="also write a Markdown report to this path")
    ta.set_defaults(func=cmd_trace_audit)
    rp = tr_sub.add_parser(
        "replay", help="re-run a suite with the same seed and compare against a trace"
    )
    rp.add_argument("path", type=Path, help="the recorded trace")
    rp.add_argument("suite")
    rp.add_argument("--agent", required=True)
    rp.add_argument("--adapter")
    rp.add_argument("--agent-name")
    rp.add_argument("--seed", type=int, help="seed (default: from --scorecard, else the suite's)")
    rp.add_argument("--episodes", type=int)
    rp.add_argument("--scorecard", type=Path)
    rp.add_argument("--backend", choices=["local", "docker"], default="local")
    rp.add_argument("--timeout", type=float, default=None)
    rp.add_argument("--base-url", default="https://api.openai.com/v1")
    rp.add_argument("--api-key-env", default="OPENAI_API_KEY")
    rp.add_argument(
        "--text-tool-calls",
        action="store_true",
        help="llm-tool-agent: replay with the strict text tool-call fallback (needed for a "
        "run whose agent name carries [text-tool-calls])",
    )
    rp.set_defaults(func=cmd_trace_replay)

    sai = sub.add_parser("sai", help="Standard Agent Interface (SAI) commands")
    sai_sub = sai.add_subparsers(dest="sai_cmd", required=True)
    chk = sai_sub.add_parser("check", help="check a JSON Lines message stream for SAI conformance")
    chk.add_argument("path", type=Path)
    chk.add_argument(
        "--level",
        choices=["basic", "standard", "full", "wm"],
        help="required level (default: report the highest achieved; exit 0 if at least basic); "
        "wm = SAI-WM, the SAI v0.2 world-model extension (standard plus world-model rules)",
    )
    chk.add_argument("--json", action="store_true", help="machine-readable output")
    chk.set_defaults(func=cmd_sai_check)
    cf = sai_sub.add_parser(
        "conformance",
        help="vendor conformance kit: check a trace (file or --exec command) and write a report",
    )
    cf.add_argument("path", type=Path, nargs="?", help="JSON Lines trace file")
    cf.add_argument(
        "--exec",
        dest="exec_cmd",
        nargs=argparse.REMAINDER,
        help="command that prints the trace on stdout (no shell); must be the last option",
    )
    cf.add_argument(
        "--level",
        choices=["basic", "standard", "full", "wm"],
        help="required level (wm = SAI-WM: standard plus the SAI v0.2 world-model rules)",
    )
    cf.add_argument(
        "--require-chain", action="store_true", help="fail if the trace is not hash-chained"
    )
    cf.add_argument("--timeout", type=float, default=60.0, help="seconds for --exec (default 60)")
    cf.add_argument(
        "--pass-env",
        action="append",
        metavar="NAME",
        help="environment variable to pass to the --exec command (repeatable); "
        "by default only PATH, HOME, LANG and TMPDIR are passed",
    )
    cf.add_argument(
        "--record-argv",
        action="store_true",
        help="record the full --exec command line in the report (default: only argv[0])",
    )
    cf.add_argument("--json", type=Path, help="write the JSON report here")
    cf.add_argument("--html", type=Path, help="write the HTML report here")
    cf.set_defaults(func=cmd_sai_conformance)
    rpol = sub.add_parser("reference-policy", help="real reference policy commands (ADR-0026)")
    rpol_sub = rpol.add_subparsers(dest="reference_policy_cmd")
    rpc = rpol_sub.add_parser(
        "check",
        help="read or fetch the pinned weights; check the sha256 and the ONNX structure",
    )
    rpc.add_argument("name", choices=["open-biped-ref-a"])
    rpc.add_argument(
        "--weights",
        type=Path,
        help="a local ONNX file (default: $PG_OPEN_BIPED_REF_A_ONNX, the cache, or the pinned "
        "release URL, which is [TBD])",
    )
    rpc.set_defaults(func=cmd_reference_policy_check)
    add_trust_commands(sub)
    add_embodiment_commands(sub)
    add_realtosim_commands(sub)
    add_recert_commands(sub)
    add_sysid_commands(sub)
    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    func = getattr(args, "func", None)
    if func is None:
        parser.print_help()
        return 0
    try:
        return int(func(args))
    except (
        SuiteError,
        PluginError,
        AgentError,
        AgentAbort,
        DockerError,
        HardwareBridgeSafetyError,
        Ros2NotInstalledError,
        ValueError,
        OSError,
        NotImplementedError,
        yaml.YAMLError,
        ArithmeticError,
        RecursionError,
    ) as exc:
        if isinstance(exc, jsonschema.ValidationError):
            print(f"error: invalid Scorecard: {_short(exc.message)}", file=sys.stderr)
        else:
            print(f"error: {_short(str(exc))}", file=sys.stderr)
        _latch_persist_alert()
        return 1
    except jsonschema.ValidationError as exc:
        print(f"error: invalid Scorecard: {_short(exc.message)}", file=sys.stderr)
        _latch_persist_alert()
        return 1
    except BaseException:
        # Any other exception (including KeyboardInterrupt) still propagates, but never
        # without the operator alert when the latch file could not be written (issue #52).
        _latch_persist_alert()
        raise


def _short(message: str, limit: int = 500) -> str:
    """Cap error messages: they may quote untrusted values (huge numbers, long strings)."""
    return message if len(message) <= limit else message[:limit] + "... (truncated)"


if __name__ == "__main__":
    raise SystemExit(main())
