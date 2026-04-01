"""Portfolio accounting and wealth calculation.

Trades execute at the CLEARING PRICE (Walrasian model), not the observed price.
"""

from dataclasses import dataclass, field

from mfg_sim.types import Action


@dataclass
class Portfolio:
    cash: float
    inventory: int
    trade_history: list[tuple[int, str, int, float]] = field(default_factory=list)

    def wealth(self, current_price: float) -> float:
        """Total wealth = cash + inventory * current_price."""
        return self.cash + self.inventory * current_price

    def execute_trade(
        self, action: Action, quantity: int, price: float, timestep: int
    ) -> bool:
        """Execute a trade at the given price (the clearing price).

        Returns True if valid, False if rejected.

        Budget validation happens at the CLEARING PRICE (post-update),
        not the observed price. This is the Walrasian clearing model.

        Buys require sufficient cash at clearing price.
        Sells require sufficient inventory.
        """
        if action == Action.BUY:
            cost = quantity * price
            if cost > self.cash:
                return False
            self.cash -= cost
            self.inventory += quantity
        elif action == Action.SELL:
            if quantity > self.inventory:
                return False
            self.cash += quantity * price
            self.inventory -= quantity
        else:  # HOLD
            quantity = 0
        self.trade_history.append((timestep, action.value, quantity, price))
        return True
