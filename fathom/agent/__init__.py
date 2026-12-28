"""Agents that plan, tune, run, check and explain the mining of fuzzy patterns, and learn from every run.

    from fathom.agent import FathomAgent
    result = FathomAgent().mine("database.txt", minSup=0.05)
    print(result.summary())
"""

VERSION = "0.1"

from fathom.agent.agent import FathomAgent, Policy, Result, terminalApproval  # noqa: E402
from fathom.agent.providers import AnthropicProvider, LocalProvider, ModelProvider, ProviderError  # noqa: E402
from fathom.agent.state import Memory  # noqa: E402

__all__ = ["AnthropicProvider", "FathomAgent", "LocalProvider", "Memory", "ModelProvider", "Policy", "ProviderError",
           "Result", "terminalApproval"]
