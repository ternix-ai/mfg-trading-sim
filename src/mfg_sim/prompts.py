"""Prompt templates for LLM agents."""

import json
import logging

from mfg_sim.types import Action, Decision, Observation

logger = logging.getLogger(__name__)

AGENT_SYSTEM_CONTEXT = """\
You are a trader in a simulated market with {population_size} other identical traders.
Your goal is to maximize your total wealth (cash + inventory * current_price) over \
{total_timesteps} timesteps.

MARKET RULES:
- Each timestep you may BUY, SELL, or HOLD.
- You specify a quantity (0 to {max_trade_quantity}).
- All traders decide simultaneously. The aggregate net demand moves the price.
- Price impact: new_price = old_price * (1 + 0.05 * net_demand / population_size)
- IMPORTANT: Trades execute at the CLEARING PRICE (the new price after all demands are \
aggregated), not the price you currently observe. If everyone buys, the price will be higher \
than what you see now, and you will pay that higher price.
- You cannot buy more than you can afford at the clearing price. You cannot sell more than \
you own.
"""

AGENT_OBSERVATION_TEMPLATE = """\
CURRENT STATE (Timestep {timestep}/{total_timesteps}):
- Current price: ${current_price:.2f}
- Recent prices (last 10): {recent_prices}
- Your cash: ${cash:.2f}
- Your inventory: {inventory} units
- Your total wealth: ${wealth:.2f}
- Max trade quantity: {max_trade_quantity}
- Population size: {population_size}

RESPOND WITH EXACTLY THIS JSON FORMAT:
{{
  "reasoning": "<your brief analysis, 2-3 sentences>",
  "action": "buy" | "sell" | "hold",
  "quantity": <integer 0 to {max_trade_quantity}>
}}
"""


def render_agent_prompt(obs: Observation) -> str:
    """Render the full prompt for an LLM agent."""
    recent = obs.price_history[-10:] if len(obs.price_history) > 10 else obs.price_history
    recent_str = ", ".join(f"${p:.2f}" for p in recent)

    system = AGENT_SYSTEM_CONTEXT.format(
        population_size=obs.population_size,
        total_timesteps=obs.total_timesteps,
        max_trade_quantity=obs.max_trade_quantity,
    )
    observation = AGENT_OBSERVATION_TEMPLATE.format(
        timestep=obs.timestep,
        total_timesteps=obs.total_timesteps,
        current_price=obs.current_price,
        recent_prices=recent_str,
        cash=obs.portfolio_cash,
        inventory=obs.portfolio_inventory,
        wealth=obs.portfolio_wealth,
        max_trade_quantity=obs.max_trade_quantity,
        population_size=obs.population_size,
    )
    return system + "\n" + observation


def parse_llm_response(agent_id: str, response_text: str) -> Decision:
    """Extract JSON from LLM response text.

    Falls back to HOLD with quantity 0 if parsing fails.
    Logs parse failures.
    """
    try:
        # Try to find JSON in the response
        text = response_text.strip()
        # Handle case where response might have text before/after JSON
        start = text.find("{")
        end = text.rfind("}") + 1
        if start == -1 or end == 0:
            raise ValueError("No JSON object found in response")

        data = json.loads(text[start:end])
        action_str = data.get("action", "hold").lower()
        quantity = int(data.get("quantity", 0))
        reasoning = data.get("reasoning", "")

        action_map = {"buy": Action.BUY, "sell": Action.SELL, "hold": Action.HOLD}
        action = action_map.get(action_str, Action.HOLD)

        if quantity < 0:
            quantity = 0

        return Decision(
            agent_id=agent_id,
            action=action,
            quantity=quantity,
            reasoning=reasoning,
        )
    except (json.JSONDecodeError, ValueError, KeyError, TypeError) as e:
        logger.warning(
            "Agent %s: failed to parse LLM response: %s. Response: %s",
            agent_id,
            e,
            response_text[:200],
        )
        return Decision(
            agent_id=agent_id,
            action=Action.HOLD,
            quantity=0,
            reasoning=f"parse_error: {e}",
        )
