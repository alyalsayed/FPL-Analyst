"""View modules for FPL AI Analyst Streamlit Dashboard."""

from fpl_analyst.app.views.overview import render_overview_view
from fpl_analyst.app.views.my_team import render_my_team_view
from fpl_analyst.app.views.captains import render_captains_view
from fpl_analyst.app.views.rankings import render_rankings_view
from fpl_analyst.app.views.transfers import render_transfers_view
from fpl_analyst.app.views.fixtures import render_fixtures_view
from fpl_analyst.app.views.differentials import render_differentials_view
from fpl_analyst.app.views.injuries import render_injuries_view
from fpl_analyst.app.views.model_lab import render_model_lab_view
from fpl_analyst.app.views.goal_distribution import render_goal_distribution_view

__all__ = [
    "render_overview_view",
    "render_my_team_view",
    "render_captains_view",
    "render_rankings_view",
    "render_transfers_view",
    "render_fixtures_view",
    "render_differentials_view",
    "render_injuries_view",
    "render_model_lab_view",
    "render_goal_distribution_view",
]
