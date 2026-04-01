"""Experiment configuration: Pydantic models and YAML loader."""

import os
from pathlib import Path

import yaml
from pydantic import BaseModel


class AgentConfig(BaseModel):
    type: str = "llm"  # "llm" | "random" | "trend" | "mean_revert" | "hold"
    count: int = 20
    model: str = "claude-haiku-4-5-20251001"
    max_tokens_per_call: int = 512
    temperature: float = 0.7


class MarketConfig(BaseModel):
    initial_price: float = 100.0
    price_impact_lambda: float = 0.05  # lambda in price update formula
    max_trade_quantity: int = 10  # max units per trade per timestep
    price_floor: float = 0.01  # minimum price (prevents zero/negative)


class SimulationConfig(BaseModel):
    timesteps: int = 50
    seed: int = 42
    api_concurrency: int = 10  # max concurrent LLM calls
    dry_run: bool = False  # if True, LLM agents use random fallback


class PortfolioConfig(BaseModel):
    initial_cash: float = 10_000.0
    initial_inventory: int = 50


class ExperimentConfig(BaseModel):
    name: str = "default"
    agents: list[AgentConfig] = [AgentConfig()]
    market: MarketConfig = MarketConfig()
    simulation: SimulationConfig = SimulationConfig()
    portfolio: PortfolioConfig = PortfolioConfig()
    output_dir: Path = Path("output")


def load_config(path: Path) -> ExperimentConfig:
    """Load and validate experiment config from YAML."""
    with open(path) as f:
        raw = yaml.safe_load(f)
    return ExperimentConfig(**raw)


def validate_api_key() -> str:
    """Read ANTHROPIC_API_KEY from environment. Raise clear error if missing."""
    key = os.environ.get("ANTHROPIC_API_KEY")
    if not key:
        raise RuntimeError(
            "ANTHROPIC_API_KEY environment variable is not set. "
            "Set it or use --dry-run to skip LLM calls."
        )
    return key
