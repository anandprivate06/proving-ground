"""Agent adapters: ``gymnasium-policy``, ``http-agent``, ``llm-tool-agent``, or plugins.

Every adapter subclasses :class:`provingground.adapters.base.AgentAdapter`.
"""

from provingground.adapters.base import AgentAdapter, AgentError, hash_path

__all__ = ["AgentAdapter", "AgentError", "hash_path"]
