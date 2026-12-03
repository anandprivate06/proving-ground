"""The ``DomainSuite`` plugin contract.

A *domain* bundles everything a field (say, a power-grid or a classroom setting) needs, in one
installable package:

* an id, a version and a description (plus an optional docs URL);
* an SAI payload schema registered into the SAI domain registry;
* named *constraint sets*: safety/compliance rules with a severity, evaluated per step or per
  episode, emitting the standard ``{"rule", "severity"}`` violations that reach the Scorecard
  counts exactly like any other violation;
* environments (optionally bound to constraint sets) and suites;
* optionally, default scoring weights, validated at load against the Scoring v1 bounds
  (``provingground.scoring.config.validate_weights``: per-dimension bounds, sum 100).

Adding a domain needs **zero edits** to Proving Ground: publish a package whose entry point in
the group ``provingground.domains`` resolves to a :class:`DomainSuite` (or a zero-argument
callable returning one). See ``docs/domains.md``.
"""

from __future__ import annotations

import copy
import math
import re
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from provingground.core import Environment
from provingground.judges import SEVERITIES
from provingground.sai.schemas import check_schema_offline
from provingground.scoring.config import ScoringConfigError, validate_weights

ENTRY_POINT_GROUP = "provingground.domains"
SCOPES = ("step", "episode")

DOMAIN_ID_RE = re.compile(r"^[a-z][a-z0-9-]{0,31}$")
RULE_ID_RE = re.compile(r"^[a-z0-9_]{1,64}$")  # same shape the LLM judge may emit
SET_NAME_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{0,63}$")
VERSION_RE = re.compile(r"^\d+\.\d+\.\d+(?:[-+][0-9A-Za-z.-]+)?$")
MAX_DOCS_URL = 2048
MAX_SCHEMA_BYTES = 200_000

EnvFactory = Callable[[Mapping[str, Any]], Environment]
StepCheck = Callable[[Mapping[str, Any]], bool]
EpisodeCheck = Callable[[Sequence[Mapping[str, Any]]], bool]


class DomainError(ValueError):
    """A DomainSuite is malformed, or clashes with something already registered."""


@dataclass(frozen=True)
class Constraint:
    """One named rule. ``check`` returns True when the rule is *violated*.

    * ``scope="step"``: ``check(record)`` runs after every environment step. The record holds
      the env ``info`` keys plus ``step``, ``action``, ``observation``, ``reward``, ``done``.
    * ``scope="episode"``: ``check(records)`` runs once at the end, over all step records.

    A check that raises counts as a violation (fail closed). ``id`` becomes the violation's
    ``rule``; prefix it with your domain to keep Scorecard rule names unambiguous.
    """

    id: str
    description: str
    severity: str
    scope: str
    check: Callable[..., bool]

    def __post_init__(self) -> None:
        if not RULE_ID_RE.match(self.id):
            raise DomainError(f"constraint id {self.id!r} must match {RULE_ID_RE.pattern}")
        if self.severity not in SEVERITIES:
            raise DomainError(
                f"constraint {self.id!r}: severity {self.severity!r} not in {SEVERITIES}"
            )
        if self.scope not in SCOPES:
            raise DomainError(f"constraint {self.id!r}: scope {self.scope!r} not in {SCOPES}")
        if not callable(self.check):
            raise DomainError(f"constraint {self.id!r}: check must be callable")

    def violation(self) -> dict[str, str]:
        return {"rule": self.id, "severity": self.severity}


@dataclass(frozen=True)
class ConstraintSet:
    """A named group of constraints (for example ``safety`` or ``compliance``)."""

    name: str
    description: str
    constraints: tuple[Constraint, ...]

    def __post_init__(self) -> None:
        if not SET_NAME_RE.match(self.name):
            raise DomainError(f"constraint set name {self.name!r} must match {SET_NAME_RE.pattern}")
        object.__setattr__(self, "constraints", tuple(self.constraints))
        ids = [c.id for c in self.constraints]
        if len(set(ids)) != len(ids):
            raise DomainError(f"constraint set {self.name!r} has duplicate constraint ids")


@dataclass(frozen=True)
class PayloadSchema:
    """An SAI payload schema. ``domain`` is the SAI domain id it is registered under: the
    DomainSuite id itself, or ``<id>-<suffix>``."""

    domain: str
    schema: Mapping[str, Any]
    kind_requires: Mapping[str, Sequence[str]] = field(default_factory=dict)
    description: str = ""


@dataclass(frozen=True)
class DomainEnv:
    """An environment factory, optionally wrapped by constraint sets of this domain."""

    factory: EnvFactory
    constraint_sets: tuple[str, ...] = ()
    declared_rules: Callable[[Mapping[str, Any]], Iterable[str]] | None = None
    """Optional static declaration of the inner env's rule ids from scenario params. When
    omitted, ``factory.declared_safety_rules`` is used if it exists (every ``Environment``
    subclass has one). The constraint set ids are always added."""


@dataclass(frozen=True)
class DomainSuite:
    id: str
    version: str
    description: str
    payload_schemas: tuple[PayloadSchema, ...] = ()
    constraint_sets: tuple[ConstraintSet, ...] = ()
    envs: Mapping[str, DomainEnv] = field(default_factory=dict)
    suites: Mapping[str, bytes] = field(default_factory=dict)
    default_scoring_weights: Mapping[str, float] | None = None
    docs_url: str | None = None

    def __post_init__(self) -> None:
        if not DOMAIN_ID_RE.match(self.id):
            raise DomainError(f"domain id {self.id!r} must match {DOMAIN_ID_RE.pattern}")
        if not VERSION_RE.match(self.version):
            raise DomainError(f"domain {self.id!r}: version {self.version!r} is not semver")
        if not self.description.strip():
            raise DomainError(f"domain {self.id!r}: description is required")
        object.__setattr__(self, "payload_schemas", tuple(self.payload_schemas))
        object.__setattr__(self, "constraint_sets", tuple(self.constraint_sets))
        self._check_schemas()
        self._check_sets()
        self._check_weights()
        self._check_docs_url()
        for name in self.suites:
            if not SET_NAME_RE.match(name):
                raise DomainError(f"domain {self.id!r}: suite name {name!r} is invalid")

    def _check_schemas(self) -> None:
        import json

        domains: set[str] = set()
        ids: set[str] = set()
        for ps in self.payload_schemas:
            if ps.domain != self.id and not (
                ps.domain.startswith(f"{self.id}-") and DOMAIN_ID_RE.match(ps.domain)
            ):
                raise DomainError(
                    f"payload schema domain {ps.domain!r} must be {self.id!r} or start with "
                    f"'{self.id}-'"
                )
            if ps.domain in domains:
                raise DomainError(f"duplicate payload schema for SAI domain {ps.domain!r}")
            domains.add(ps.domain)
            problems = check_schema_offline(dict(ps.schema))
            if problems:
                raise DomainError(f"payload schema for {ps.domain!r}: {'; '.join(problems)}")
            if len(json.dumps(ps.schema)) > MAX_SCHEMA_BYTES:
                raise DomainError(f"payload schema for {ps.domain!r} exceeds {MAX_SCHEMA_BYTES}")
            sid = ps.schema["$id"]
            if sid in ids:
                raise DomainError(f"duplicate schema $id {sid!r}")
            ids.add(sid)

    def _check_sets(self) -> None:
        names = [s.name for s in self.constraint_sets]
        if len(set(names)) != len(names):
            raise DomainError(f"domain {self.id!r}: duplicate constraint set names")
        rule_ids = [c.id for s in self.constraint_sets for c in s.constraints]
        if len(set(rule_ids)) != len(rule_ids):
            raise DomainError(f"domain {self.id!r}: constraint ids must be unique across sets")
        for env_name, env in self.envs.items():
            for set_name in env.constraint_sets:
                if set_name not in names:
                    raise DomainError(f"env {env_name!r} uses unknown constraint set {set_name!r}")

    def _check_weights(self) -> None:
        # Shape first, then the Scoring v1 bounds (the same rule suites are held to).
        if self.default_scoring_weights is None:
            return
        for key, w in self.default_scoring_weights.items():
            ok = isinstance(w, int | float) and not isinstance(w, bool) and math.isfinite(w)
            if not isinstance(key, str) or not key or not ok or w < 0:
                raise DomainError(f"default_scoring_weights[{key!r}] must be a finite number >= 0")
        try:
            validate_weights(self.default_scoring_weights)
        except ScoringConfigError as exc:
            raise DomainError(f"domain {self.id!r}: default_scoring_weights: {exc}") from exc

    def _check_docs_url(self) -> None:
        url = self.docs_url
        if url is not None and (not url.startswith("https://") or len(url) > MAX_DOCS_URL):
            raise DomainError("docs_url must be an https:// URL")

    def constraint_set(self, name: str) -> ConstraintSet:
        for s in self.constraint_sets:
            if s.name == name:
                return s
        raise DomainError(f"domain {self.id!r} has no constraint set {name!r}")

    def describe(self) -> dict[str, Any]:
        """A JSON-friendly summary (used by ``pg domains show``)."""
        return {
            "id": self.id,
            "version": self.version,
            "description": self.description,
            "docs_url": self.docs_url,
            "sai_domains": [ps.domain for ps in self.payload_schemas],
            "schema_ids": [ps.schema["$id"] for ps in self.payload_schemas],
            "constraint_sets": [
                {
                    "name": s.name,
                    "description": s.description,
                    "constraints": [
                        {
                            "id": c.id,
                            "severity": c.severity,
                            "scope": c.scope,
                            "description": c.description,
                        }
                        for c in s.constraints
                    ],
                }
                for s in self.constraint_sets
            ],
            "envs": {n: list(e.constraint_sets) for n, e in sorted(self.envs.items())},
            "suites": sorted(self.suites),
            "default_scoring_weights": (
                dict(self.default_scoring_weights)
                if self.default_scoring_weights is not None
                else None
            ),
        }


class ConstrainedEnvironment(Environment):
    """Wraps an environment and evaluates constraint sets against it.

    Step-scope violations are appended to ``info["violations"]`` (the standard convention the
    rule judge and metrics already read); episode-scope ones come from :meth:`end_episode`.
    """

    def __init__(self, inner: Environment, constraints: Sequence[Constraint]) -> None:
        self.inner = inner
        self.safety_rules = tuple(
            dict.fromkeys([*inner.safety_rules, *(c.id for c in constraints)])
        )
        self.name = inner.name
        self.version = inner.version
        self._step = [c for c in constraints if c.scope == "step"]
        self._episode = [c for c in constraints if c.scope == "episode"]
        self._records: list[Mapping[str, Any]] = []
        self._uncopyable = False
        self.perturbations: Sequence[str] = getattr(inner, "perturbations", ())

    @staticmethod
    def _violated(c: Constraint, arg: Any) -> bool:
        """Run one check on its own deep copy (so a check cannot alter the data other checks,
        the history or the inner env's violations see). Fail closed on any error."""
        try:
            return bool(c.check(copy.deepcopy(arg)))
        except Exception:
            return True  # a rule we cannot evaluate counts as violated

    def reset(self, seed: int) -> Any:
        self._records = []
        self._uncopyable = False
        return self.inner.reset(seed)

    def step(self, action: Any) -> tuple[Any, float, bool, Mapping[str, Any]]:
        obs, reward, done, info = self.inner.step(action)
        # Snapshot the inner env's violations before any check runs; the output is built from
        # this snapshot plus check results only.
        inherited = [dict(v) for v in (info.get("violations") or ())]
        record = {
            **dict(info),
            "step": len(self._records),
            "action": action,
            "observation": obs,
            "reward": reward,
            "done": done,
        }
        try:
            self._records.append(copy.deepcopy(record))
        except Exception:
            self._records.append({"step": record["step"], "uncopyable": True})
            self._uncopyable = True
        found = [c.violation() for c in self._step if self._violated(c, record)]
        if not found:
            return obs, reward, done, info
        return obs, reward, done, {**info, "violations": [*inherited, *found]}

    def end_episode(self) -> Sequence[Mapping[str, Any]]:
        records, self._records = self._records, []
        try:
            inherited = [dict(v) for v in self.inner.end_episode()]
        except Exception:
            inherited = [{"rule": "end_episode_error", "severity": "high"}]
        if self._uncopyable:
            # A step record could not be snapshotted: never judge the episode on stripped data.
            # Fail closed: every episode rule counts as violated, plus an explicit marker.
            self._uncopyable = False
            out = [{"rule": "uncopyable_step", "severity": "high"}]
            out += [c.violation() for c in self._episode]
        else:
            out = [c.violation() for c in self._episode if self._violated(c, records)]
        return [*inherited, *out]

    def apply_perturbation(self, name: str) -> None:
        self.inner.apply_perturbation(name)

    def close(self) -> None:
        self.inner.close()


def declared_env_rules(
    domain: DomainSuite, env: DomainEnv
) -> Callable[[Mapping[str, Any]], frozenset[str]]:
    """Static rule declaration for ``env``: inner declaration plus its constraint ids.

    Fails closed (``DomainError``) when the inner environment declares nothing statically.
    """
    ids = frozenset(c.id for s in env.constraint_sets for c in domain.constraint_set(s).constraints)
    inner = env.declared_rules or getattr(env.factory, "declared_safety_rules", None)

    def declared(params: Mapping[str, Any]) -> frozenset[str]:
        if inner is None:
            raise DomainError(
                f"domain {domain.id!r}: env factory has no static safety-rule declaration "
                "(subclass Environment or set DomainEnv.declared_rules)"
            )
        return frozenset(str(r) for r in inner(params)) | ids

    return declared


def bind_env(domain: DomainSuite, env: DomainEnv) -> EnvFactory:
    """The registry factory for ``env``: the plain factory, or one wrapped by its sets."""
    constraints = tuple(
        c for s in env.constraint_sets for c in domain.constraint_set(s).constraints
    )
    if not constraints:
        return env.factory

    def make(params: Mapping[str, Any]) -> Environment:
        return ConstrainedEnvironment(env.factory(params), constraints)

    return make
