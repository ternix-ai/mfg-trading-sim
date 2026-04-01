"""Tests for the clearing mechanism."""

import pytest

from mfg_sim.market import ClearingMechanism
from mfg_sim.types import Action, Decision


class TestClearingMechanism:
    def test_zero_net_demand_price_unchanged(self, market: ClearingMechanism):
        """Zero net demand should not change the price."""
        decisions = [
            Decision("a1", Action.BUY, 5, "test"),
            Decision("a2", Action.SELL, 5, "test"),
        ]
        new_price = market.clear(decisions, population_size=2)
        assert new_price == 100.0

    def test_all_buy_price_increases(self, market: ClearingMechanism):
        """All agents buying should increase the price."""
        decisions = [
            Decision("a1", Action.BUY, 10, "test"),
            Decision("a2", Action.BUY, 10, "test"),
        ]
        new_price = market.clear(decisions, population_size=2)
        # net_demand = 20, new_price = 100 * (1 + 0.05 * 20 / 2) = 100 * 1.5 = 150
        assert new_price == pytest.approx(150.0)

    def test_all_sell_price_decreases(self, market: ClearingMechanism):
        """All agents selling should decrease the price."""
        decisions = [
            Decision("a1", Action.SELL, 10, "test"),
            Decision("a2", Action.SELL, 10, "test"),
        ]
        new_price = market.clear(decisions, population_size=2)
        # net_demand = -20, new_price = 100 * (1 + 0.05 * (-20) / 2) = 100 * 0.5 = 50
        assert new_price == pytest.approx(50.0)

    def test_price_floor(self):
        """Price should not go below the floor."""
        market = ClearingMechanism(
            initial_price=1.0, price_impact_lambda=0.5, price_floor=0.01
        )
        decisions = [Decision("a1", Action.SELL, 100, "test")]
        new_price = market.clear(decisions, population_size=1)
        assert new_price == 0.01

    def test_hold_excluded_from_net_demand(self, market: ClearingMechanism):
        """HOLD decisions should not affect the price."""
        decisions = [
            Decision("a1", Action.HOLD, 10, "test"),  # quantity ignored
            Decision("a2", Action.HOLD, 5, "test"),
        ]
        new_price = market.clear(decisions, population_size=2)
        assert new_price == 100.0

    def test_price_history_updated(self, market: ClearingMechanism):
        """Price history should grow after each clear."""
        assert len(market.price_history) == 1
        decisions = [Decision("a1", Action.BUY, 5, "test")]
        market.clear(decisions, population_size=1)
        assert len(market.price_history) == 2

    def test_timestep_increments(self, market: ClearingMechanism):
        assert market.timestep == 0
        decisions = [Decision("a1", Action.HOLD, 0, "test")]
        market.clear(decisions, population_size=1)
        assert market.timestep == 1

    def test_single_agent(self):
        """Single agent buying should move price."""
        market = ClearingMechanism(initial_price=100.0, price_impact_lambda=0.05)
        decisions = [Decision("a1", Action.BUY, 10, "test")]
        new_price = market.clear(decisions, population_size=1)
        # net_demand = 10, new_price = 100 * (1 + 0.05 * 10 / 1) = 100 * 1.5 = 150
        assert new_price == pytest.approx(150.0)

    def test_large_population(self):
        """Price impact should be diluted with large populations."""
        market = ClearingMechanism(initial_price=100.0, price_impact_lambda=0.05)
        decisions = [Decision(f"a{i}", Action.BUY, 1, "test") for i in range(100)]
        new_price = market.clear(decisions, population_size=100)
        # net_demand = 100, new_price = 100 * (1 + 0.05 * 100 / 100) = 100 * 1.05 = 105
        assert new_price == pytest.approx(105.0)

    def test_get_state(self, market: ClearingMechanism):
        state = market.get_state()
        assert state.price == 100.0
        assert state.timestep == 0
        assert state.price_history == [100.0]

    def test_configurable_price_floor(self):
        market = ClearingMechanism(
            initial_price=100.0, price_impact_lambda=0.05, price_floor=10.0
        )
        decisions = [Decision("a1", Action.SELL, 100, "test")]
        new_price = market.clear(decisions, population_size=1)
        assert new_price == 10.0
