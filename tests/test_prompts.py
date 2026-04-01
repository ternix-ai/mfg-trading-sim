"""Tests for prompt rendering and LLM response parsing."""

import pytest

from mfg_sim.prompts import parse_llm_response, render_agent_prompt
from mfg_sim.types import Action, Observation


class TestRenderPrompt:
    def test_contains_price(self, sample_observation: Observation):
        prompt = render_agent_prompt(sample_observation)
        assert "$100.00" in prompt

    def test_contains_population_size(self, sample_observation: Observation):
        prompt = render_agent_prompt(sample_observation)
        assert "20" in prompt

    def test_contains_json_format(self, sample_observation: Observation):
        prompt = render_agent_prompt(sample_observation)
        assert '"action"' in prompt
        assert '"quantity"' in prompt
        assert '"reasoning"' in prompt

    def test_contains_clearing_price_warning(self, sample_observation: Observation):
        prompt = render_agent_prompt(sample_observation)
        assert "CLEARING PRICE" in prompt

    def test_recent_prices_truncated(self):
        """Should only show last 10 prices."""
        obs = Observation(
            current_price=100.0,
            price_history=[float(i) for i in range(20)],
            portfolio_cash=10000.0,
            portfolio_inventory=50,
            portfolio_wealth=15000.0,
            timestep=19,
            total_timesteps=50,
            max_trade_quantity=10,
            population_size=20,
        )
        prompt = render_agent_prompt(obs)
        # Should have prices 10-19, not 0-9
        assert "$10.00" in prompt
        assert "$19.00" in prompt

    def test_early_timestep_few_prices(self):
        """Early timesteps with < 10 prices should work fine."""
        obs = Observation(
            current_price=101.0,
            price_history=[100.0, 101.0],
            portfolio_cash=10000.0,
            portfolio_inventory=50,
            portfolio_wealth=15050.0,
            timestep=1,
            total_timesteps=50,
            max_trade_quantity=10,
            population_size=20,
        )
        prompt = render_agent_prompt(obs)
        assert "$100.00" in prompt
        assert "$101.00" in prompt


class TestParseLlmResponse:
    def test_valid_json(self):
        response = '{"reasoning": "Price is low", "action": "buy", "quantity": 5}'
        decision = parse_llm_response("agent_0", response)
        assert decision.action == Action.BUY
        assert decision.quantity == 5
        assert decision.reasoning == "Price is low"

    def test_json_with_surrounding_text(self):
        response = 'Here is my analysis:\n{"reasoning": "Selling", "action": "sell", "quantity": 3}\nDone.'
        decision = parse_llm_response("agent_0", response)
        assert decision.action == Action.SELL
        assert decision.quantity == 3

    def test_malformed_json_fallback_hold(self):
        response = "I think I should buy some"
        decision = parse_llm_response("agent_0", response)
        assert decision.action == Action.HOLD
        assert decision.quantity == 0
        assert "parse_error" in decision.reasoning

    def test_missing_action_defaults_hold(self):
        response = '{"reasoning": "hmm", "quantity": 5}'
        decision = parse_llm_response("agent_0", response)
        assert decision.action == Action.HOLD

    def test_negative_quantity_zeroed(self):
        response = '{"reasoning": "test", "action": "buy", "quantity": -5}'
        decision = parse_llm_response("agent_0", response)
        assert decision.quantity == 0

    def test_hold_action(self):
        response = '{"reasoning": "waiting", "action": "hold", "quantity": 0}'
        decision = parse_llm_response("agent_0", response)
        assert decision.action == Action.HOLD
        assert decision.quantity == 0
