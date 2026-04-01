"""Shared types used across all modules.

This module exists to break circular imports. market.py and portfolio.py
need Action/Decision/Observation but should not import from agent.py.
"""

from dataclasses import dataclass
from enum import Enum


class Action(Enum):
    BUY = "buy"
    SELL = "sell"
    HOLD = "hold"


@dataclass
class Decision:
    agent_id: str
    action: Action
    quantity: int
    reasoning: str  # LLM reasoning text or rule description
    token_usage: int = 0  # tokens consumed (0 for baselines)


@dataclass
class Observation:
    """What an agent sees each timestep."""

    current_price: float
    price_history: list[float]  # all prices up to now
    portfolio_cash: float
    portfolio_inventory: int
    portfolio_wealth: float
    timestep: int
    total_timesteps: int
    max_trade_quantity: int
    population_size: int  # total number of agents in the simulation
