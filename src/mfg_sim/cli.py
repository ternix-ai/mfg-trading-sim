"""CLI entry point for mfg-sim."""

import asyncio
import json
import logging
import math
from pathlib import Path

import click

from mfg_sim.analysis import (
    compare_runs,
    plot_action_distribution,
    plot_price_series,
    plot_wealth_distribution,
    summary_statistics,
)
from mfg_sim.config import ExperimentConfig, load_config
from mfg_sim.simulation import SimulationRun


@click.group()
@click.option("--verbose", "-v", is_flag=True, help="Enable verbose logging")
def cli(verbose: bool) -> None:
    """Mean-Field Game Trading Simulation"""
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )


@cli.command()
@click.argument("config_path", type=click.Path(exists=True))
@click.option("--dry-run", is_flag=True, help="Use random fallback instead of LLM calls")
@click.option("--seed", type=int, default=None, help="Override random seed")
@click.option("--timesteps", type=int, default=None, help="Override timestep count")
@click.option(
    "--agents",
    type=int,
    default=None,
    help=(
        "Scale total agent count. Multi-group configs scale proportionally "
        "(rounded to nearest int, minimum 1 per group). Single-group configs "
        "override the count directly."
    ),
)
@click.option("--output-dir", type=click.Path(), default=None, help="Override output directory")
def run(
    config_path: str,
    dry_run: bool,
    seed: int | None,
    timesteps: int | None,
    agents: int | None,
    output_dir: str | None,
) -> None:
    """Run a simulation from a YAML config file."""
    config = load_config(Path(config_path))

    # Apply CLI overrides
    if dry_run:
        config.simulation.dry_run = True
    if seed is not None:
        config.simulation.seed = seed
    if timesteps is not None:
        config.simulation.timesteps = timesteps
    if output_dir is not None:
        config.output_dir = Path(output_dir)
    if agents is not None:
        _scale_agents(config, agents)

    sim = SimulationRun(config)
    result_dir = asyncio.run(sim.run())
    click.echo(f"Simulation complete. Output: {result_dir}")


def _scale_agents(config: ExperimentConfig, target_total: int) -> None:
    """Scale agent counts to reach target_total.

    Single-group: override directly.
    Multi-group: scale proportionally, round to nearest int, min 1 per group.
    If rounding causes total != target, adjust the largest group.
    """
    if len(config.agents) == 1:
        config.agents[0].count = target_total
        return

    current_total = sum(ac.count for ac in config.agents)
    if current_total == 0:
        return

    ratio = target_total / current_total
    for ac in config.agents:
        ac.count = max(1, round(ac.count * ratio))

    # Adjust largest group if rounding drifted
    actual_total = sum(ac.count for ac in config.agents)
    if actual_total != target_total:
        largest = max(config.agents, key=lambda ac: ac.count)
        largest.count += target_total - actual_total


@cli.command()
@click.argument("run_dir", type=click.Path(exists=True))
@click.option(
    "--plots",
    multiple=True,
    default=["all"],
    type=click.Choice(["price", "wealth", "actions", "all"]),
)
def analyze(run_dir: str, plots: tuple[str, ...]) -> None:
    """Generate analysis plots for a completed simulation run."""
    run_path = Path(run_dir)
    plot_set = set(plots)
    do_all = "all" in plot_set

    if do_all or "price" in plot_set:
        plot_price_series(run_path)
        click.echo("Generated: price_series.png")
    if do_all or "wealth" in plot_set:
        plot_wealth_distribution(run_path)
        click.echo("Generated: wealth_distribution.png")
    if do_all or "actions" in plot_set:
        plot_action_distribution(run_path)
        click.echo("Generated: action_distribution.png")

    stats = summary_statistics(run_path)
    click.echo("\nSummary Statistics:")
    click.echo(json.dumps(stats, indent=2))


@cli.command()
@click.argument("run_dirs", nargs=-1, type=click.Path(exists=True))
@click.option("--output", type=click.Path(), default=None)
def compare(run_dirs: tuple[str, ...], output: str | None) -> None:
    """Compare price series across multiple simulation runs."""
    if len(run_dirs) < 2:
        click.echo("Need at least 2 run directories to compare.", err=True)
        return
    out = Path(output) if output else None
    compare_runs([Path(d) for d in run_dirs], out)
    click.echo(f"Comparison plot saved to: {out or 'comparison.png'}")
