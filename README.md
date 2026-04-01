# MFG Trading Simulator

Mean-Field Game trading simulator where LLM-powered agents trade a single item to maximize wealth. Agent decisions aggregate into a clearing price (the mean field), and we observe emergent market dynamics.

## Quickstart

```bash
pip install -e ".[dev]"

# Dry run (no API key needed)
mfg-sim run configs/default.yaml --dry-run

# Full run with LLM agents
export ANTHROPIC_API_KEY=sk-...
mfg-sim run configs/default.yaml

# Analyze results
mfg-sim analyze output/<run_dir>/

# Compare runs
mfg-sim compare output/<run1>/ output/<run2>/
```

## How It Works

Each timestep:
1. Every agent observes the current price and their portfolio
2. Each agent independently decides to BUY, SELL, or HOLD (via Claude Haiku)
3. All decisions are aggregated: `net_demand = total_buy - total_sell`
4. Clearing price is computed: `new_price = old_price * (1 + lambda * net_demand / N)`
5. Trades settle at the clearing price (Walrasian model)

This is a **mean-field game**: agents don't interact directly. They interact with the aggregate distribution (price) that emerges from collective behavior.

## Configuration

Experiments are defined in YAML:

```yaml
name: "my-experiment"
agents:
  - type: llm          # or: random, trend, mean_revert, hold
    count: 20
    model: "claude-haiku-4-5-20251001"
    temperature: 0.7
market:
  initial_price: 100.0
  price_impact_lambda: 0.05
  max_trade_quantity: 10
simulation:
  timesteps: 50
  seed: 42
portfolio:
  initial_cash: 10000.0
  initial_inventory: 50
```

CLI overrides: `--dry-run`, `--seed`, `--timesteps`, `--agents`, `--output-dir`

## Agent Types

| Type | Strategy |
|------|----------|
| `llm` | Claude Haiku reasons about price, portfolio, and market dynamics |
| `random` | Random action and quantity |
| `trend` | Buys on rising prices, sells on falling (lookback=5) |
| `mean_revert` | Buys below MA, sells above (lookback=10, threshold=2%) |
| `hold` | Never trades (control group) |

## Output

Each run produces:
- `prices.csv` — price at each timestep
- `portfolios.csv` — agent portfolios at each timestep
- `decisions.csv` — every agent decision with reasoning
- `transcripts/` — full LLM prompt/response pairs
- `plots/` — price series, wealth distribution, action distribution

## Tests

```bash
pytest tests/ -v          # all tests (no API calls)
pytest tests/ --cov=mfg_sim  # with coverage
```

## Cost

~$5 per 100-agent, 50-timestep run with Haiku.
