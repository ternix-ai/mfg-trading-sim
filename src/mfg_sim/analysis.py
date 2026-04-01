"""Post-hoc analysis: matplotlib plots and summary statistics."""

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


def plot_price_series(run_dir: Path, output_path: Path | None = None) -> None:
    """Load prices.csv, plot price over timesteps."""
    prices = pd.read_csv(run_dir / "prices.csv")
    fig, ax = plt.subplots(figsize=(12, 6))
    ax.plot(prices["timestep"], prices["price"], linewidth=1.5)
    ax.set_xlabel("Timestep")
    ax.set_ylabel("Price ($)")
    ax.set_title("Price Series")
    ax.grid(True, alpha=0.3)
    out = output_path or (run_dir / "plots" / "price_series.png")
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_wealth_distribution(run_dir: Path, output_path: Path | None = None) -> None:
    """Box plot of agent wealth at final timestep."""
    portfolios = pd.read_csv(run_dir / "portfolios.csv")
    final_step = portfolios["timestep"].max()
    final = portfolios[portfolios["timestep"] == final_step]

    fig, ax = plt.subplots(figsize=(10, 6))
    # Group by agent type prefix
    final = final.copy()
    final["agent_type"] = final["agent_id"].str.extract(r"^([a-z_]+)_\d+$")[0]
    types = final["agent_type"].unique()
    data = [final[final["agent_type"] == t]["wealth"].values for t in types]
    ax.boxplot(data, labels=types)
    ax.set_ylabel("Wealth ($)")
    ax.set_title(f"Wealth Distribution at Timestep {final_step}")
    ax.grid(True, alpha=0.3)
    out = output_path or (run_dir / "plots" / "wealth_distribution.png")
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_action_distribution(run_dir: Path, output_path: Path | None = None) -> None:
    """Stacked bar chart of buy/sell/hold counts per timestep."""
    decisions = pd.read_csv(run_dir / "decisions.csv")
    action_counts = decisions.groupby(["timestep", "action"]).size().unstack(fill_value=0)

    fig, ax = plt.subplots(figsize=(14, 6))
    action_counts.plot(kind="bar", stacked=True, ax=ax, width=0.9)
    ax.set_xlabel("Timestep")
    ax.set_ylabel("Count")
    ax.set_title("Action Distribution Over Time")
    ax.legend(title="Action")
    # Reduce x-tick density for readability
    step = max(1, len(action_counts) // 20)
    ax.set_xticks(range(0, len(action_counts), step))
    ax.set_xticklabels(action_counts.index[::step])
    out = output_path or (run_dir / "plots" / "action_distribution.png")
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)


def compare_runs(run_dirs: list[Path], output_path: Path | None = None) -> None:
    """Overlay price series from multiple runs on one plot."""
    fig, ax = plt.subplots(figsize=(12, 6))
    for run_dir in run_dirs:
        prices = pd.read_csv(run_dir / "prices.csv")
        label = run_dir.name
        ax.plot(prices["timestep"], prices["price"], linewidth=1.5, label=label)
    ax.set_xlabel("Timestep")
    ax.set_ylabel("Price ($)")
    ax.set_title("Price Series Comparison")
    ax.legend()
    ax.grid(True, alpha=0.3)
    out = output_path or Path("comparison.png")
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)


def summary_statistics(run_dir: Path) -> dict:
    """Return dict with price volatility, mean wealth, wealth gini,
    action entropy, and basic convergence metrics."""
    prices = pd.read_csv(run_dir / "prices.csv")
    portfolios = pd.read_csv(run_dir / "portfolios.csv")
    decisions = pd.read_csv(run_dir / "decisions.csv")

    price_series = prices["price"]
    final_step = portfolios["timestep"].max()
    final_wealth = portfolios[portfolios["timestep"] == final_step]["wealth"]

    # Price volatility (std of returns)
    returns = price_series.pct_change().dropna()
    price_volatility = returns.std()

    # Mean wealth
    mean_wealth = final_wealth.mean()

    # Gini coefficient
    sorted_wealth = final_wealth.sort_values().values
    n = len(sorted_wealth)
    if n > 0 and sorted_wealth.sum() > 0:
        index = range(1, n + 1)
        gini = (2 * sum(i * w for i, w in zip(index, sorted_wealth))) / (
            n * sorted_wealth.sum()
        ) - (n + 1) / n
    else:
        gini = 0.0

    # Action entropy (average per-timestep)
    action_counts = decisions.groupby(["timestep", "action"]).size().unstack(fill_value=0)
    import numpy as np

    entropies = []
    for _, row in action_counts.iterrows():
        probs = row.values / row.values.sum()
        probs = probs[probs > 0]
        entropies.append(-sum(p * np.log2(p) for p in probs))
    action_entropy = sum(entropies) / len(entropies) if entropies else 0.0

    # Convergence: price change in last 10 steps vs first 10
    last_10_vol = returns.tail(10).std() if len(returns) >= 10 else returns.std()
    first_10_vol = returns.head(10).std() if len(returns) >= 10 else returns.std()

    return {
        "price_volatility": float(price_volatility),
        "mean_wealth": float(mean_wealth),
        "wealth_gini": float(gini),
        "action_entropy": float(action_entropy),
        "early_volatility": float(first_10_vol),
        "late_volatility": float(last_10_vol),
        "final_price": float(price_series.iloc[-1]),
        "initial_price": float(price_series.iloc[0]),
    }
