"""Integration tests for the simulation loop (dry-run mode)."""

import pytest

from mfg_sim.config import (
    AgentConfig,
    ExperimentConfig,
    MarketConfig,
    PortfolioConfig,
    SimulationConfig,
)
from mfg_sim.simulation import SimulationRun


@pytest.mark.asyncio
async def test_dry_run_completes(tmp_path):
    """Full simulation with random agents should complete."""
    config = ExperimentConfig(
        name="test-dry-run",
        agents=[AgentConfig(type="random", count=10)],
        market=MarketConfig(),
        simulation=SimulationConfig(timesteps=20, seed=42, dry_run=True),
        portfolio=PortfolioConfig(),
        output_dir=tmp_path,
    )
    sim = SimulationRun(config)
    output_dir = await sim.run()
    assert output_dir.exists()


@pytest.mark.asyncio
async def test_output_files_exist(tmp_path):
    """Output directory should contain expected files."""
    config = ExperimentConfig(
        name="test-output",
        agents=[AgentConfig(type="random", count=5)],
        market=MarketConfig(),
        simulation=SimulationConfig(timesteps=5, seed=42, dry_run=True),
        portfolio=PortfolioConfig(),
        output_dir=tmp_path,
    )
    sim = SimulationRun(config)
    output_dir = await sim.run()

    assert (output_dir / "prices.csv").exists()
    assert (output_dir / "portfolios.csv").exists()
    assert (output_dir / "decisions.csv").exists()
    assert (output_dir / "config.yaml").exists()


@pytest.mark.asyncio
async def test_prices_csv_has_correct_rows(tmp_path):
    """prices.csv should have one row per timestep."""
    import csv

    config = ExperimentConfig(
        name="test-prices",
        agents=[AgentConfig(type="random", count=5)],
        market=MarketConfig(),
        simulation=SimulationConfig(timesteps=10, seed=42, dry_run=True),
        portfolio=PortfolioConfig(),
        output_dir=tmp_path,
    )
    sim = SimulationRun(config)
    output_dir = await sim.run()

    with open(output_dir / "prices.csv") as f:
        reader = csv.DictReader(f)
        rows = list(reader)
    assert len(rows) == 10


@pytest.mark.asyncio
async def test_mixed_agent_types(tmp_path):
    """Simulation with mixed agent types should work."""
    config = ExperimentConfig(
        name="test-mixed",
        agents=[
            AgentConfig(type="random", count=3),
            AgentConfig(type="trend", count=2),
            AgentConfig(type="mean_revert", count=2),
            AgentConfig(type="hold", count=1),
        ],
        market=MarketConfig(),
        simulation=SimulationConfig(timesteps=15, seed=42, dry_run=True),
        portfolio=PortfolioConfig(),
        output_dir=tmp_path,
    )
    sim = SimulationRun(config)
    output_dir = await sim.run()
    assert output_dir.exists()


@pytest.mark.asyncio
async def test_frozen_config_saved(tmp_path):
    """Frozen config should be saved in the output directory."""
    import yaml

    config = ExperimentConfig(
        name="test-frozen",
        agents=[AgentConfig(type="hold", count=3)],
        market=MarketConfig(initial_price=200.0),
        simulation=SimulationConfig(timesteps=3, seed=99, dry_run=True),
        portfolio=PortfolioConfig(),
        output_dir=tmp_path,
    )
    sim = SimulationRun(config)
    output_dir = await sim.run()

    with open(output_dir / "config.yaml") as f:
        frozen = yaml.safe_load(f)
    assert frozen["name"] == "test-frozen"
    assert frozen["market"]["initial_price"] == 200.0
    assert frozen["simulation"]["seed"] == 99


@pytest.mark.asyncio
async def test_exception_handling_in_gather(tmp_path):
    """Exceptions from agent.decide should be caught and replaced with HOLD."""
    from unittest.mock import AsyncMock

    from mfg_sim.agent import Agent
    from mfg_sim.types import Action, Decision, Observation

    class FailingAgent(Agent):
        async def decide(self, observation: Observation) -> Decision:
            raise RuntimeError("API failed")

    config = ExperimentConfig(
        name="test-exception",
        agents=[AgentConfig(type="hold", count=2)],
        market=MarketConfig(),
        simulation=SimulationConfig(timesteps=3, seed=42, dry_run=True),
        portfolio=PortfolioConfig(),
        output_dir=tmp_path,
    )
    sim = SimulationRun(config)
    sim._initialize()

    # Replace first agent with a failing agent, keeping portfolio mappings consistent
    old_id = sim.agents[0].agent_id
    sim.agents[0] = FailingAgent("failing_0")
    sim.portfolios["failing_0"] = sim.portfolios.pop(old_id)

    # Should not raise — the exception should be caught and replaced with HOLD
    await sim._run_timestep(0)
