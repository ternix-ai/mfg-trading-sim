"""Agent protocol and implementations: LLM agent and rule-based baselines."""

import random
from abc import ABC, abstractmethod

import anthropic

from mfg_sim.prompts import parse_llm_response, render_agent_prompt
from mfg_sim.types import Action, Decision, Observation


class Agent(ABC):
    def __init__(self, agent_id: str):
        self.agent_id = agent_id

    @abstractmethod
    async def decide(self, observation: Observation) -> Decision:
        """Given an observation, return a trading decision."""
        ...


class LLMAgent(Agent):
    """Agent that uses Claude to make trading decisions.

    Rate-limit handling: relies on the anthropic SDK's built-in retry
    mechanism (default 2 retries with exponential backoff for 429 errors).
    If all retries are exhausted, the exception propagates up to the
    gather() call where return_exceptions=True catches it and the
    simulation substitutes a HOLD decision.
    """

    def __init__(
        self,
        agent_id: str,
        client: anthropic.AsyncAnthropic,
        model: str,
        max_tokens: int,
        temperature: float,
    ):
        super().__init__(agent_id)
        self.client = client
        self.model = model
        self.max_tokens = max_tokens
        self.temperature = temperature

    async def decide(self, observation: Observation) -> Decision:
        prompt = render_agent_prompt(observation)
        response = await self.client.messages.create(
            model=self.model,
            max_tokens=self.max_tokens,
            temperature=self.temperature,
            messages=[{"role": "user", "content": prompt}],
        )
        response_text = response.content[0].text
        decision = parse_llm_response(self.agent_id, response_text)
        decision.token_usage = response.usage.input_tokens + response.usage.output_tokens
        return decision


class RandomAgent(Agent):
    """Baseline: random action with random quantity.

    Pseudocode:
        action = random.choice([BUY, SELL, HOLD])
        if action == HOLD:
            quantity = 0
        else:
            quantity = random.randint(1, max_trade_quantity)
    """

    async def decide(self, observation: Observation) -> Decision:
        action = random.choice(list(Action))
        quantity = (
            0
            if action == Action.HOLD
            else random.randint(1, observation.max_trade_quantity)
        )
        return Decision(
            agent_id=self.agent_id,
            action=action,
            quantity=quantity,
            reasoning="random",
        )


class TrendFollowerAgent(Agent):
    """Baseline: buys when price is rising, sells when falling.

    Pseudocode:
        lookback = 5
        if len(price_history) < lookback + 1: HOLD
        price_change = current_price - price_history[-lookback]
        if price_change > 0: BUY qty=3
        elif price_change < 0: SELL qty=3
        else: HOLD
    """

    LOOKBACK: int = 5
    DEFAULT_QUANTITY: int = 3

    async def decide(self, observation: Observation) -> Decision:
        history = observation.price_history
        if len(history) < self.LOOKBACK + 1:
            return Decision(
                self.agent_id, Action.HOLD, 0, "trend: insufficient history"
            )

        price_change = observation.current_price - history[-(self.LOOKBACK)]
        qty = min(self.DEFAULT_QUANTITY, observation.max_trade_quantity)
        if price_change > 0:
            return Decision(
                self.agent_id, Action.BUY, qty, f"trend: +{price_change:.2f}"
            )
        elif price_change < 0:
            return Decision(
                self.agent_id, Action.SELL, qty, f"trend: {price_change:.2f}"
            )
        else:
            return Decision(self.agent_id, Action.HOLD, 0, "trend: flat")


class MeanReverterAgent(Agent):
    """Baseline: buys when price is below moving average, sells when above.

    Pseudocode:
        lookback = 10, threshold = 0.02
        if len(price_history) < lookback: HOLD
        ma = mean(price_history[-lookback:])
        deviation = (current_price - ma) / ma
        if deviation < -0.02: BUY qty=5
        elif deviation > 0.02: SELL qty=5
        else: HOLD
    """

    LOOKBACK: int = 10
    THRESHOLD: float = 0.02
    DEFAULT_QUANTITY: int = 5

    async def decide(self, observation: Observation) -> Decision:
        history = observation.price_history
        if len(history) < self.LOOKBACK:
            return Decision(
                self.agent_id, Action.HOLD, 0, "mean_revert: insufficient history"
            )

        window = history[-self.LOOKBACK :]
        ma = sum(window) / len(window)
        deviation = (observation.current_price - ma) / ma
        qty = min(self.DEFAULT_QUANTITY, observation.max_trade_quantity)

        if deviation < -self.THRESHOLD:
            return Decision(
                self.agent_id, Action.BUY, qty, f"mean_revert: dev={deviation:.3f}"
            )
        elif deviation > self.THRESHOLD:
            return Decision(
                self.agent_id, Action.SELL, qty, f"mean_revert: dev={deviation:.3f}"
            )
        else:
            return Decision(
                self.agent_id, Action.HOLD, 0, f"mean_revert: dev={deviation:.3f}"
            )


class HoldAgent(Agent):
    """Baseline: always holds. Useful as a control group."""

    async def decide(self, observation: Observation) -> Decision:
        return Decision(self.agent_id, Action.HOLD, 0, "hold: always hold")


AGENT_TYPE_MAP: dict[str, type[Agent]] = {
    "random": RandomAgent,
    "trend": TrendFollowerAgent,
    "mean_revert": MeanReverterAgent,
    "hold": HoldAgent,
}


def create_agents(
    configs: list, client: anthropic.AsyncAnthropic | None
) -> list[Agent]:
    """Factory function: creates agent instances from config list."""
    agents: list[Agent] = []
    agent_counter = 0
    for cfg in configs:
        for i in range(cfg.count):
            agent_id = f"{cfg.type}_{agent_counter}"
            if cfg.type == "llm":
                if client is None:
                    # Dry-run mode: use RandomAgent as fallback
                    agents.append(RandomAgent(agent_id))
                else:
                    agents.append(
                        LLMAgent(
                            agent_id=agent_id,
                            client=client,
                            model=cfg.model,
                            max_tokens=cfg.max_tokens_per_call,
                            temperature=cfg.temperature,
                        )
                    )
            else:
                agent_cls = AGENT_TYPE_MAP.get(cfg.type)
                if agent_cls is None:
                    raise ValueError(f"Unknown agent type: {cfg.type}")
                agents.append(agent_cls(agent_id))
            agent_counter += 1
    return agents
