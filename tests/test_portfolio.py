"""Tests for portfolio accounting."""

import pytest

from mfg_sim.portfolio import Portfolio
from mfg_sim.types import Action


class TestPortfolio:
    def test_wealth_calculation(self, portfolio: Portfolio):
        # cash=10000, inventory=50, price=100 -> wealth=15000
        assert portfolio.wealth(100.0) == pytest.approx(15000.0)

    def test_wealth_at_different_price(self, portfolio: Portfolio):
        assert portfolio.wealth(200.0) == pytest.approx(20000.0)

    def test_buy_within_budget(self, portfolio: Portfolio):
        success = portfolio.execute_trade(Action.BUY, 5, 100.0, 0)
        assert success is True
        assert portfolio.cash == pytest.approx(9500.0)
        assert portfolio.inventory == 55

    def test_buy_exceeding_budget_rejected(self, portfolio: Portfolio):
        # 200 units * $100 = $20,000 > $10,000 cash
        success = portfolio.execute_trade(Action.BUY, 200, 100.0, 0)
        assert success is False
        assert portfolio.cash == pytest.approx(10000.0)  # unchanged
        assert portfolio.inventory == 50  # unchanged

    def test_sell_within_inventory(self, portfolio: Portfolio):
        success = portfolio.execute_trade(Action.SELL, 10, 100.0, 0)
        assert success is True
        assert portfolio.cash == pytest.approx(11000.0)
        assert portfolio.inventory == 40

    def test_sell_exceeding_inventory_rejected(self, portfolio: Portfolio):
        success = portfolio.execute_trade(Action.SELL, 60, 100.0, 0)
        assert success is False
        assert portfolio.cash == pytest.approx(10000.0)
        assert portfolio.inventory == 50

    def test_hold_no_change(self, portfolio: Portfolio):
        success = portfolio.execute_trade(Action.HOLD, 0, 100.0, 0)
        assert success is True
        assert portfolio.cash == pytest.approx(10000.0)
        assert portfolio.inventory == 50

    def test_trade_history_recorded(self, portfolio: Portfolio):
        portfolio.execute_trade(Action.BUY, 5, 100.0, 0)
        portfolio.execute_trade(Action.SELL, 3, 110.0, 1)
        assert len(portfolio.trade_history) == 2
        assert portfolio.trade_history[0] == (0, "buy", 5, 100.0)
        assert portfolio.trade_history[1] == (1, "sell", 3, 110.0)

    def test_buy_exact_budget(self, portfolio: Portfolio):
        """Buying exactly what you can afford should succeed."""
        success = portfolio.execute_trade(Action.BUY, 100, 100.0, 0)
        assert success is True
        assert portfolio.cash == pytest.approx(0.0)
        assert portfolio.inventory == 150

    def test_sell_all_inventory(self, portfolio: Portfolio):
        success = portfolio.execute_trade(Action.SELL, 50, 100.0, 0)
        assert success is True
        assert portfolio.cash == pytest.approx(15000.0)
        assert portfolio.inventory == 0
