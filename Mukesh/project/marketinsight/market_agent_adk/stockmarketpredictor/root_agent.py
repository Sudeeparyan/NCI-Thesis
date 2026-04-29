"""ADK entrypoint for the MarketInsight app.

The ADK web loader looks for `stockmarketpredictor.root_agent` when the
agents directory contains a `stockmarketpredictor/` app folder.
"""

try:
    from agent import agent as root_agent
except ImportError:  # pragma: no cover
    from market_agent_adk.agent import agent as root_agent

agent = root_agent
