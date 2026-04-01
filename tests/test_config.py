"""Tests for configuration loading and validation."""

import pytest
import yaml

from mfg_sim.config import (
    AgentConfig,
    ExperimentConfig,
    MarketConfig,
    PortfolioConfig,
    SimulationConfig,
    load_config,
    validate_api_key,
)


class TestLoadConfig:
    def test_load_valid_yaml(self, tmp_path):
        config_data = {
            "name": "test",
            "agents": [{"type": "random", "count": 5}],
            "market": {"initial_price": 50.0},
            "simulation": {"timesteps": 10},
        }
        config_file = tmp_path / "config.yaml"
        with open(config_file, "w") as f:
            yaml.dump(config_data, f)

        config = load_config(config_file)
        assert config.name == "test"
        assert config.agents[0].type == "random"
        assert config.agents[0].count == 5
        assert config.market.initial_price == 50.0

    def test_defaults_applied(self, tmp_path):
        config_file = tmp_path / "config.yaml"
        with open(config_file, "w") as f:
            yaml.dump({"name": "minimal"}, f)

        config = load_config(config_file)
        assert config.simulation.timesteps == 50
        assert config.portfolio.initial_cash == 10000.0
        assert config.market.price_floor == 0.01

    def test_multiple_agent_groups(self, tmp_path):
        config_data = {
            "name": "multi",
            "agents": [
                {"type": "llm", "count": 10},
                {"type": "random", "count": 5},
                {"type": "trend", "count": 3},
            ],
        }
        config_file = tmp_path / "config.yaml"
        with open(config_file, "w") as f:
            yaml.dump(config_data, f)

        config = load_config(config_file)
        assert len(config.agents) == 3
        assert sum(ac.count for ac in config.agents) == 18


class TestValidateApiKey:
    def test_missing_key_raises(self, monkeypatch):
        monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
        with pytest.raises(RuntimeError, match="ANTHROPIC_API_KEY"):
            validate_api_key()

    def test_valid_key_returns(self, monkeypatch):
        monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-test-123")
        key = validate_api_key()
        assert key == "sk-test-123"


class TestExperimentConfig:
    def test_default_config(self):
        config = ExperimentConfig()
        assert config.name == "default"
        assert len(config.agents) == 1
        assert config.agents[0].type == "llm"

    def test_price_floor_configurable(self):
        config = ExperimentConfig(market=MarketConfig(price_floor=5.0))
        assert config.market.price_floor == 5.0
