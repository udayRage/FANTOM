"""Agents that plan, tune, run, check and explain the mining of fuzzy patterns, and learn from every run.

    from atfpm.agent import AtfpmAgent
    result = AtfpmAgent().mine("database.txt", minSup=0.05)
    print(result.summary())
"""

VERSION = "0.1"

from atfpm.agent.agent import AtfpmAgent, Policy, Result, terminalApproval  # noqa: E402
from atfpm.agent.providers import AnthropicProvider, LocalProvider, ModelProvider, ProviderError  # noqa: E402
from atfpm.agent.state import Memory  # noqa: E402

__all__ = ["AnthropicProvider", "AtfpmAgent", "LocalProvider", "Memory", "ModelProvider", "Policy", "ProviderError",
           "Result", "terminalApproval"]
