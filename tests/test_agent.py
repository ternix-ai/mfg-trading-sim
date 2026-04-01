"""Tests for agent implementations."""

import pytest

from mfg_sim.agent import (
    HoldAgent,
    MeanReverterAgent,
    RandomAgent,
    TrendFollowerAgent,
)
from mfg_sim.types import Action, Observation


def make_obs(
    price: float = 100.0,
    history: list[float] | None = None,
    cash: float = 10000.0,
    inventory: int = 50,
    timestep: int = 0,
) -> Observation:
    if history is None:
        history = [100.0]
    return Observation(
        current_price=price,
        price_history=history,
        portfolio_cash=cash,
        portfolio_inventory=inventory,
        portfolio_wealth=cash + inventory * price,
        timestep=timestep,
        total_timesteps=50,
        max_trade_quantity=10,
        population_size=20,
    )


class TestRandomAgent:
    @pytest.mark.asyncio
    async def test_produces_valid_decision(self):
        agent = RandomAgent("rand_0")
        decision = await agent.decide(make_obs())
        assert decision.agent_id == "rand_0"
        assert decision.action in list(Action)
        assert 0 <= decision.quantity <= 10
        assert decision.reasoning == "random"

    @pytest.mark.asyncio
    async def test_hold_has_zero_quantity(self):
        """If random picks HOLD, quantity must be 0."""
        agent = RandomAgent("rand_0")
        # Run multiple times to increase chance of hitting HOLD
        for _ in range(100):
            decision = await agent.decide(make_obs())
            if decision.action == Action.HOLD:
                assert decision.quantity == 0
                return
        # If we never hit HOLD in 100 tries, that's fine (probabilistic)


class TestTrendFollowerAgent:
    @pytest.mark.asyncio
    async def test_insufficient_history_holds(self):
        agent = TrendFollowerAgent("trend_0")
        obs = make_obs(history=[100.0, 101.0])  # only 2 entries, need 6
        decision = await agent.decide(obs)
        assert decision.action == Action.HOLD

    @pytest.mark.asyncio
    async def test_rising_price_buys(self):
        agent = TrendFollowerAgent("trend_0")
        history = [90.0, 92.0, 94.0, 96.0, 98.0, 100.0]
        obs = make_obs(price=100.0, history=history)
        decision = await agent.decide(obs)
        assert decision.action == Action.BUY
        assert decision.quantity == 3

    @pytest.mark.asyncio
    async def test_falling_price_sells(self):
        agent = TrendFollowerAgent("trend_0")
        history = [110.0, 108.0, 106.0, 104.0, 102.0, 100.0]
        obs = make_obs(price=100.0, history=history)
        decision = await agent.decide(obs)
        assert decision.action == Action.SELL
        assert decision.quantity == 3

    @pytest.mark.asyncio
    async def test_flat_price_holds(self):
        agent = TrendFollowerAgent("trend_0")
        history = [100.0, 100.0, 100.0, 100.0, 100.0, 100.0]
        obs = make_obs(price=100.0, history=history)
        decision = await agent.decide(obs)
        assert decision.action == Action.HOLD


class TestMeanReverterAgent:
    @pytest.mark.asyncio
    async def test_insufficient_history_holds(self):
        agent = MeanReverterAgent("mr_0")
        obs = make_obs(history=[100.0] * 5)
        decision = await agent.decide(obs)
        assert decision.action == Action.HOLD

    @pytest.mark.asyncio
    async def test_price_below_ma_buys(self):
        agent = MeanReverterAgent("mr_0")
        # MA of last 10 = 105, current = 100, deviation = -4.76% < -2%
        history = [105.0] * 10
        obs = make_obs(price=100.0, history=history)
        decision = await agent.decide(obs)
        assert decision.action == Action.BUY

    @pytest.mark.asyncio
    async def test_price_above_ma_sells(self):
        agent = MeanReverterAgent("mr_0")
        # MA of last 10 = 95, current = 100, deviation = +5.26% > +2%
        history = [95.0] * 10
        obs = make_obs(price=100.0, history=history)
        decision = await agent.decide(obs)
        assert decision.action == Action.SELL

    @pytest.mark.asyncio
    async def test_price_near_ma_holds(self):
        agent = MeanReverterAgent("mr_0")
        # MA = 100, current = 100.5, deviation = +0.5% < 2%
        history = [100.0] * 10
        obs = make_obs(price=100.5, history=history)
        decision = await agent.decide(obs)
        assert decision.action == Action.HOLD


class TestHoldAgent:
    @pytest.mark.asyncio
    async def test_always_holds(self):
        agent = HoldAgent("hold_0")
        decision = await agent.decide(make_obs())
        assert decision.action == Action.HOLD
        assert decision.quantity == 0
