"""FPL Analyst — Intelligent Transfer Recommendation & Replacement Engine.

Modularized transfer optimization subpackage providing:
- Squad problem diagnostics (urgency scoring, injury flags, fixture cliffs)
- Single-player replacement matching (position, budget, club limits, 1/3/5-GW xP gains)
- Multi-gameweek projections (1-GW, 3-GW, 5-GW expected returns)
- Multi-criteria ranking (xP Gain, Value for Money, Differential Potential, Long-Term Run)
- Side-by-side tactical comparisons with underlying metrics (xG, xA, form, FDR)
- Transfer combo simulation with FPL rule validation, hit penalties, and starting XI re-optimization
- Dual transfer combo search and historical backtesting
"""

from fpl_analyst.optimization.transfers.projections import (
    build_fixture_index,
    compute_multi_gw_projection,
)
from fpl_analyst.optimization.transfers.diagnostics import (
    diagnose_squad_problems,
)
from fpl_analyst.optimization.transfers.candidates import (
    find_replacement_candidates,
)
from fpl_analyst.optimization.transfers.simulation import (
    simulate_transfer_combination,
)
from fpl_analyst.optimization.transfers.market import (
    get_market_transfer_targets,
)
from fpl_analyst.optimization.transfers.combos import (
    find_dual_transfer_combos,
)
from fpl_analyst.optimization.transfers.backtest import (
    backtest_transfer_strategies,
)

__all__ = [
    "build_fixture_index",
    "compute_multi_gw_projection",
    "diagnose_squad_problems",
    "find_replacement_candidates",
    "simulate_transfer_combination",
    "get_market_transfer_targets",
    "find_dual_transfer_combos",
    "backtest_transfer_strategies",
]
