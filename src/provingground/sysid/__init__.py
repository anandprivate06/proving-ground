"""System-ID calibration score (ADR-0023): fit actuator friction, delay and strength from logs.

Evidence, not certification: a fit says how well a simple actuator model, and the simulator's
nominal parameters, reproduce the supplied logs. Every setting is [VALIDATE].
"""

from provingground.sysid.config import SysidConfig, SysidConfigError, parse_config, read_config
from provingground.sysid.fit import FitError, FitSettings, fit_joint
from provingground.sysid.log import (
    ActuatorLog,
    ActuatorLogError,
    JointLog,
    parse_actuator_log,
    read_actuator_log,
)
from provingground.sysid.report import (
    SuiteRanges,
    SysidReportError,
    build_report,
    load_report,
    report_digest,
    sign_report,
    validate_report,
    verify_report,
)
from provingground.sysid.synthetic import generate, render

__all__ = [
    "ActuatorLog",
    "ActuatorLogError",
    "FitError",
    "FitSettings",
    "JointLog",
    "SuiteRanges",
    "SysidConfig",
    "SysidConfigError",
    "SysidReportError",
    "build_report",
    "fit_joint",
    "generate",
    "load_report",
    "parse_actuator_log",
    "parse_config",
    "read_actuator_log",
    "read_config",
    "render",
    "report_digest",
    "sign_report",
    "validate_report",
    "verify_report",
]
