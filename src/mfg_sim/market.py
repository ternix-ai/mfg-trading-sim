"""Clearing mechanism: aggregates agent demands and computes clearing price.

Uses Walrasian clearing: agents submit demand at the observed price,
but trades settle at the clearing (post-update) price.
"""

from dataclasses import dataclass

from mfg_sim.types import Action, Decision


@dataclass
class MarketState:
    price: float
    timestep: int
    price_history: list[float]


class ClearingMechanism:
    def __init__(
        self,
        initial_price: float,
        price_impact_lambda: float,
        price_floor: float = 0.01,
    ):
        self.price = initial_price
        self.lambda_ = price_impact_lambda
        self.price_floor = price_floor
        self.price_history: list[float] = [initial_price]
        self.timestep: int = 0

    def clear(self, decisions: list[Decision], population_size: int) -> float:
        """Aggregate decisions into net demand and compute clearing price.

        Walrasian clearing: agents submit demand at the observed price,
        but trades settle at the clearing (post-update) price.

        net_demand = sum(qty for BUY) - sum(qty for SELL)
        new_price = old_price * (1 + lambda * net_demand / population_size)

        HOLD decisions are excluded from net_demand (quantity ignored).
        Price is floored at price_floor (default 0.01).

        Returns the clearing price.
        """
        net_demand = 0
        for d in decisions:
            if d.action == Action.BUY:
                net_demand += d.quantity
            elif d.action == Action.SELL:
                net_demand -= d.quantity
            # Action.HOLD: no contribution to net_demand

        new_price = self.price * (1 + self.lambda_ * net_demand / population_size)
        new_price = max(new_price, self.price_floor)
        self.price = new_price
        self.timestep += 1
        self.price_history.append(new_price)
        return new_price

    def get_state(self) -> MarketState:
        return MarketState(
            price=self.price,
            timestep=self.timestep,
            price_history=list(self.price_history),
        )
