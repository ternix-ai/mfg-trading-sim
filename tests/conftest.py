"""Shared test fixtures."""

import pytest

from mfg_sim.config import (
    AgentConfig,
    ExperimentConfig,
    MarketConfig,
    PortfolioConfig,
    SimulationConfig,
)
from mfg_sim.market import ClearingMechanism
from mfg_sim.portfolio import Portfolio
from mfg_sim.types import Action, Decision, Observation


@pytest.fixture
def market() -> ClearingMechanism:
    return ClearingMechanism(initial_price=100.0, price_impact_lambda=0.05)


@pytest.fixture
def portfolio() -> Portfolio:
    return Portfolio(cash=10000.0, inventory=50)


@pytest.fixture
def sample_observation() -> Observation:
    return Observation(
        current_price=100.0,
        price_history=[100.0],
        portfolio_cash=10000.0,
        portfolio_inventory=50,
        portfolio_wealth=15000.0,
        timestep=0,
        total_timesteps=50,
        max_trade_quantity=10,
        population_size=20,
    )


@pytest.fixture
def dry_run_config(tmp_path) -> ExperimentConfig:
    return ExperimentConfig(
        name="test",
        agents=[AgentConfig(type="random", count=10)],
        market=MarketConfig(),
        simulation=SimulationConfig(timesteps=5, dry_run=True),
        portfolio=PortfolioConfig(),
        output_dir=tmp_path / "output",
    )
