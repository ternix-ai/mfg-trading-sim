"""Structured JSON/CSV logging and transcript writer."""

import csv
import json
from io import TextIOWrapper
from pathlib import Path
from typing import IO

from mfg_sim.types import Decision


class SimulationLogger:
    def __init__(self, output_dir: Path):
        self.output_dir = output_dir
        self.transcript_dir = output_dir / "transcripts"
        self.transcript_dir.mkdir(parents=True, exist_ok=True)
        (output_dir / "plots").mkdir(parents=True, exist_ok=True)

        # Open CSV files and writers
        self._prices_fh: IO[str] = open(output_dir / "prices.csv", "w", newline="")
        self._portfolios_fh: IO[str] = open(
            output_dir / "portfolios.csv", "w", newline=""
        )
        self._decisions_fh: IO[str] = open(
            output_dir / "decisions.csv", "w", newline=""
        )

        self._prices_writer = csv.writer(self._prices_fh)
        self._prices_writer.writerow(["timestep", "price"])

        self._portfolios_writer = csv.writer(self._portfolios_fh)
        self._portfolios_writer.writerow(
            ["timestep", "agent_id", "cash", "inventory", "wealth"]
        )

        self._decisions_writer = csv.writer(self._decisions_fh)
        self._decisions_writer.writerow(
            [
                "timestep",
                "agent_id",
                "action",
                "quantity",
                "executed",
                "reasoning",
                "token_usage",
            ]
        )

    def log_price(self, timestep: int, price: float) -> None:
        self._prices_writer.writerow([timestep, f"{price:.6f}"])

    def log_decision(
        self, timestep: int, decision: Decision, executed: bool
    ) -> None:
        self._decisions_writer.writerow(
            [
                timestep,
                decision.agent_id,
                decision.action.value,
                decision.quantity,
                executed,
                decision.reasoning[:200],  # truncate long reasoning
                decision.token_usage,
            ]
        )

    def log_portfolios(
        self, timestep: int, portfolios: dict, price: float
    ) -> None:
        for agent_id, portfolio in portfolios.items():
            self._portfolios_writer.writerow(
                [
                    timestep,
                    agent_id,
                    f"{portfolio.cash:.2f}",
                    portfolio.inventory,
                    f"{portfolio.wealth(price):.2f}",
                ]
            )

    def save_transcript(
        self, agent_id: str, timestep: int, prompt: str, response: str
    ) -> None:
        """Save full LLM prompt/response to transcripts/agent_{id}_t{step}.json."""
        path = self.transcript_dir / f"agent_{agent_id}_t{timestep}.json"
        with open(path, "w") as f:
            json.dump(
                {
                    "agent_id": agent_id,
                    "timestep": timestep,
                    "prompt": prompt,
                    "response": response,
                },
                f,
                indent=2,
            )

    def flush(self) -> None:
        """Flush all open file handles. Called after each timestep for crash safety."""
        self._prices_fh.flush()
        self._portfolios_fh.flush()
        self._decisions_fh.flush()

    def close(self) -> None:
        """Close all file handles. Called during finalize."""
        self._prices_fh.close()
        self._portfolios_fh.close()
        self._decisions_fh.close()
