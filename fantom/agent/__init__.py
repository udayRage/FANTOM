"""Agents that plan, tune, run, check and explain the mining of fuzzy patterns, and learn from every run.

    from fantom.agent import FantomAgent
    result = FantomAgent().mine("database.txt", minSup=0.05)
    print(result.summary())
"""

VERSION = "0.1"

from fantom.agent.agent import FantomAgent, Policy, Result, terminalApproval  # noqa: E402
from fantom.agent.providers import AnthropicProvider, LocalProvider, ModelProvider, ProviderError  # noqa: E402
from fantom.agent.state import Memory  # noqa: E402

__all__ = ["AnthropicProvider", "FantomAgent", "LocalProvider", "Memory", "ModelProvider", "Policy", "ProviderError",
           "Result", "terminalApproval"]
