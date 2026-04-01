"""SimulationRun orchestrator: the main simulation loop."""

import asyncio
import logging
import random as random_module
from datetime import datetime
from pathlib import Path

import yaml

from mfg_sim.agent import Agent, create_agents
from mfg_sim.config import ExperimentConfig, validate_api_key
from mfg_sim.logging_ import SimulationLogger
from mfg_sim.market import ClearingMechanism
from mfg_sim.portfolio import Portfolio
from mfg_sim.types import Action, Decision, Observation

logger = logging.getLogger(__name__)


class SimulationRun:
    def __init__(self, config: ExperimentConfig):
        self.config = config
        self.market: ClearingMechanism
        self.agents: list[Agent] = []
        self.portfolios: dict[str, Portfolio] = {}
        self.sim_logger: SimulationLogger
        self.run_id: str
        self.output_dir: Path
        self.semaphore: asyncio.Semaphore

    async def run(self) -> Path:
        """Execute the full simulation. Returns path to output directory."""
        self._initialize()
        logger.info(
            "Starting simulation '%s' (run_id=%s): %d agents, %d timesteps",
            self.config.name,
            self.run_id,
            len(self.agents),
            self.config.simulation.timesteps,
        )
        for t in range(self.config.simulation.timesteps):
            await self._run_timestep(t)
            if (t + 1) % 10 == 0:
                logger.info(
                    "Timestep %d/%d complete. Price: $%.2f",
                    t + 1,
                    self.config.simulation.timesteps,
                    self.market.price,
                )
        self._finalize()
        logger.info("Simulation complete. Output: %s", self.output_dir)
        return self.output_dir

    async def _run_timestep(self, t: int) -> None:
        """Walrasian clearing timestep:
        1. Build observation for each agent (using current/pre-clearing price)
        2. Gather all agent decisions (concurrent with semaphore)
        3. Handle any exceptions from gather (replace with HOLD)
        4. Clear market (compute clearing price from aggregate demand)
        5. Execute valid trades at the CLEARING PRICE, reject invalid ones
        6. Log everything, flush after each timestep
        """
        observations = self._build_observations(t)

        async def _decide_with_semaphore(agent: Agent, obs: Observation) -> Decision:
            async with self.semaphore:
                return await agent.decide(obs)

        # return_exceptions=True: failed decisions come back as Exception
        # objects instead of crashing the gather.
        results = await asyncio.gather(
            *[
                _decide_with_semaphore(agent, obs)
                for agent, obs in zip(self.agents, observations)
            ],
            return_exceptions=True,
        )

        # Replace exceptions with HOLD decisions
        decisions: list[Decision] = []
        for i, result in enumerate(results):
            if isinstance(result, Exception):
                agent_id = self.agents[i].agent_id
                logger.warning(
                    "Agent %s decision failed at t=%d: %s. Substituting HOLD.",
                    agent_id,
                    t,
                    result,
                )
                decisions.append(
                    Decision(
                        agent_id=agent_id,
                        action=Action.HOLD,
                        quantity=0,
                        reasoning=f"error_fallback: {type(result).__name__}: {result}",
                    )
                )
            else:
                decisions.append(result)

        # Walrasian clearing: compute clearing price from all demands
        new_price = self.market.clear(decisions, len(self.agents))

        # Execute trades at the clearing price
        for decision in decisions:
            portfolio = self.portfolios[decision.agent_id]
            success = portfolio.execute_trade(
                decision.action, decision.quantity, new_price, t
            )
            self.sim_logger.log_decision(t, decision, success)

        self.sim_logger.log_price(t, new_price)
        self.sim_logger.log_portfolios(t, self.portfolios, new_price)
        self.sim_logger.flush()

    def _build_observations(self, timestep: int) -> list[Observation]:
        """Create per-agent observations from current market + portfolio state."""
        market_state = self.market.get_state()
        observations = []
        for agent in self.agents:
            portfolio = self.portfolios[agent.agent_id]
            observations.append(
                Observation(
                    current_price=market_state.price,
                    price_history=list(market_state.price_history),
                    portfolio_cash=portfolio.cash,
                    portfolio_inventory=portfolio.inventory,
                    portfolio_wealth=portfolio.wealth(market_state.price),
                    timestep=timestep,
                    total_timesteps=self.config.simulation.timesteps,
                    max_trade_quantity=self.config.market.max_trade_quantity,
                    population_size=len(self.agents),
                )
            )
        return observations

    def _initialize(self) -> None:
        """Set up market, agents, portfolios, logger, output directory."""
        # Seed for reproducibility
        random_module.seed(self.config.simulation.seed)

        self.run_id = datetime.now().strftime("%Y%m%d_%H%M%S%f")
        self.output_dir = self.config.output_dir / f"{self.run_id}_{self.config.name}"
        self.output_dir.mkdir(parents=True, exist_ok=True)

        # Save frozen config
        with open(self.output_dir / "config.yaml", "w") as f:
            yaml.dump(self.config.model_dump(mode="json"), f, default_flow_style=False)

        self.market = ClearingMechanism(
            initial_price=self.config.market.initial_price,
            price_impact_lambda=self.config.market.price_impact_lambda,
            price_floor=self.config.market.price_floor,
        )

        # Determine if we need an API client
        needs_llm = any(ac.type == "llm" for ac in self.config.agents)
        client = None
        if needs_llm and not self.config.simulation.dry_run:
            api_key = validate_api_key()
            client = __import__("anthropic").AsyncAnthropic(api_key=api_key)

        self.agents = create_agents(self.config.agents, client)
        self.portfolios = {
            agent.agent_id: Portfolio(
                cash=self.config.portfolio.initial_cash,
                inventory=self.config.portfolio.initial_inventory,
            )
            for agent in self.agents
        }

        self.sim_logger = SimulationLogger(self.output_dir)
        self.semaphore = asyncio.Semaphore(self.config.simulation.api_concurrency)

    def _finalize(self) -> None:
        """Flush logs, save final summary, close file handles."""
        self.sim_logger.flush()
        self.sim_logger.close()
