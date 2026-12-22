"""Transfer optimization, diagnostics, planning, market targets, and simulation endpoints."""

from __future__ import annotations

import logging
from typing import Optional
from fastapi import APIRouter, HTTPException

from fpl_analyst.services.fpl_service import fpl_service as service
from fpl_analyst.optimization.squad import optimize_squad, recommend_transfers
from fpl_analyst.optimization.transfers import (
    diagnose_squad_problems,
    find_replacement_candidates,
    simulate_transfer_combination,
)
from fpl_analyst.api.schemas import (
    OptimizeSquadRequest,
    OptimizeTransfersRequest,
    SimulateTransferRequest,
    DualCombosRequest,
    MultiGWPlanRequest,
)

logger = logging.getLogger(__name__)
router = APIRouter()


@router.post("/optimize/squad")
async def optimize_squad_endpoint(req: OptimizeSquadRequest):
    """Solve integer linear program to find the highest expected points squad."""
    try:
        preds_df = service.compute_predictions(req.gameweek)
        res = optimize_squad(
            predictions_df=preds_df,
            budget=req.budget,
            existing_squad=req.existing_squad,
            free_transfers=req.free_transfers,
        )
        return res
    except Exception as e:
        logger.error("Squad optimization failed: %s", e)
        raise HTTPException(status_code=500, detail=f"Optimization failed: {str(e)}")


@router.post("/optimize/transfers")
async def optimize_transfers_endpoint(req: OptimizeTransfersRequest):
    """Calculate the best transfer combinations."""
    try:
        preds_df = service.compute_predictions(req.gameweek)
        options = recommend_transfers(
            predictions_df=preds_df,
            current_squad=req.current_squad,
            bank=req.bank,
            free_transfers=req.free_transfers,
            max_transfers=req.max_transfers,
        )
        return {"gameweek": req.gameweek, "options": options}
    except Exception as e:
        logger.error("Transfer optimization failed: %s", e)
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/transfers/diagnostics/{manager_id}")
async def get_transfer_diagnostics(manager_id: int, gameweek: Optional[int] = None):
    """Diagnose problems in a manager's squad (injuries, tough fixtures, cold form)."""
    try:
        gw = gameweek or service.determine_target_gameweek()
        team_data = service.get_manager_team_data(manager_id, gw)
        squad = team_data.get("squad", [])
        preds = service.compute_predictions(gw)
        diag = diagnose_squad_problems(
            squad,
            preds,
            target_gw=gw,
            fixtures_df=service.fixtures_df,
            teams_df=service.teams_df,
        )
        return {
            "manager_id": manager_id,
            "gameweek": gw,
            "bank": team_data.get("manager", {}).get("bank", 0.0),
            "diagnostics": diag,
        }
    except Exception as e:
        logger.error("Error diagnosing squad for manager %d: %s", manager_id, e)
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/transfers/targets")
async def get_market_transfer_targets_endpoint(gameweek: Optional[int] = None, limit: int = 10):
    """Market Transfer Radar: Top Transfer-In targets, position leaders, budget enablers, and sell-offs."""
    try:
        gw = gameweek or service.determine_target_gameweek()
        return service.get_transfer_market_targets(gameweek=gw, limit=limit)
    except Exception as e:
        logger.error("Error generating market transfer targets: %s", e)
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/transfers/replacements/{player_id}")
async def get_player_replacements(
    player_id: int,
    manager_id: Optional[int] = None,
    gameweek: Optional[int] = None,
    bank: float = 0.0,
    strategy: str = "expected_points",
    limit: int = 8,
    free_transfers: int = 1,
):
    """Find position-matched, budget-compliant replacement candidates with 1/3/5-GW xP gains."""
    try:
        gw = gameweek or service.determine_target_gameweek()
        preds = service.compute_predictions(gw)

        p_row = preds[preds["player_id"] == player_id]
        if p_row.empty:
            service.load_data()
            raw_p = service.players_df[service.players_df["id"] == player_id]
            if raw_p.empty:
                raise HTTPException(status_code=404, detail="Player not found")
            outgoing = raw_p.iloc[0].to_dict()
            outgoing["player_id"] = player_id
            outgoing["price"] = round(outgoing.get("now_cost", 50) / 10.0, 1)
        else:
            outgoing = p_row.iloc[0].to_dict()

        squad = []
        if manager_id:
            team_data = service.get_manager_team_data(manager_id, gw)
            squad = team_data.get("squad", [])
            if bank == 0.0:
                bank = float(team_data.get("manager", {}).get("bank", 0.0))

        reps = find_replacement_candidates(
            outgoing_player=outgoing,
            current_squad=squad,
            bank=bank,
            predictions_df=preds,
            target_gw=gw,
            sort_strategy=strategy,
            max_results=limit,
            free_transfers=free_transfers,
            fixtures_df=service.fixtures_df,
            teams_df=service.teams_df,
        )
        return {
            "player_id": player_id,
            "outgoing_player": outgoing.get("web_name", f"Player {player_id}"),
            "position": outgoing.get("position", "MID"),
            "gameweek": gw,
            "bank": bank,
            "strategy": strategy,
            "replacements": reps,
        }
    except Exception as e:
        logger.error("Error finding replacements for player %d: %s", player_id, e)
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/transfers/dual-combos")
async def find_dual_transfer_combos_endpoint(req: DualCombosRequest):
    """Find optimal 2-player transfer moves (Upgrade + Enabler pairs)."""
    try:
        service.load_data()
        gw = req.gameweek or service.determine_target_gameweek()
        preds = service.compute_predictions(gw)
        preds_map = {int(r["player_id"]): r for r in preds.to_dict("records")} if (preds is not None and not preds.empty) else {}

        squad_players = []
        for pid in req.current_squad:
            if pid in preds_map:
                squad_players.append(dict(preds_map[pid]))
            elif getattr(service, "players_df", None) is not None and not service.players_df.empty:
                p_orig = service.players_df[service.players_df["id"] == pid]
                if not p_orig.empty:
                    row = p_orig.iloc[0].to_dict()
                    row["player_id"] = pid
                    row["price"] = round(row.get("now_cost", 50) / 10.0, 1)
                    squad_players.append(row)
            else:
                squad_players.append({"player_id": pid, "web_name": f"P{pid}", "position": "MID", "price": 5.0, "team": "Team_A"})

        combos = service.find_dual_transfer_combos(
            current_squad=squad_players,
            bank=req.bank,
            free_transfers=req.free_transfers,
            gameweek=gw,
            limit=req.limit,
        )
        return {"gameweek": gw, "combos": combos}
    except Exception as e:
        logger.exception("Error finding dual transfer combos: %s", e)
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/transfers/multi-gw-plan")
async def plan_multi_gameweek_transfers_endpoint(req: MultiGWPlanRequest):
    """Plan transfers across 5 or 10 Gameweeks evaluating timing, rolling, and hits."""
    try:
        service.load_data()
        sgw = req.start_gw or service.determine_target_gameweek()
        preds = service.compute_predictions(sgw)
        preds_map = {int(r["player_id"]): r for r in preds.to_dict("records")} if (preds is not None and not preds.empty) else {}

        squad_players = []
        for pid in req.current_squad:
            if pid in preds_map:
                squad_players.append(dict(preds_map[pid]))
            elif getattr(service, "players_df", None) is not None and not service.players_df.empty:
                p_orig = service.players_df[service.players_df["id"] == pid]
                if not p_orig.empty:
                    row = p_orig.iloc[0].to_dict()
                    row["player_id"] = pid
                    row["price"] = round(row.get("now_cost", 50) / 10.0, 1)
                    squad_players.append(row)
            else:
                squad_players.append({"player_id": pid, "web_name": f"P{pid}", "position": "MID", "price": 5.0, "team": "Team_A"})

        return service.plan_multi_gameweek_transfers(
            current_squad=squad_players,
            bank=req.bank,
            free_transfers=req.free_transfers,
            start_gw=sgw,
            horizon=req.horizon,
        )
    except Exception as e:
        logger.error("Error generating multi-gameweek transfer plan: %s", e)
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/transfers/backtest/history")
async def get_transfer_backtest(min_gw: int = 1, max_gw: Optional[int] = None):
    """Historical backtest benchmark evaluating Model xP transfer selection against Form and Hold strategies."""
    try:
        return service.backtest_transfer_strategies(min_gw=min_gw, max_gw=max_gw)
    except Exception as e:
        logger.error("Error running transfer strategy backtest: %s", e)
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/transfers/simulate")
async def simulate_transfers_endpoint(req: SimulateTransferRequest):
    """Simulate applying a set of transfers and compute net points gain after transfer hits."""
    try:
        gw = req.gameweek or service.determine_target_gameweek()
        preds = service.compute_predictions(gw)
        squad_players = []
        for pid in req.current_squad:
            p_match = preds[preds["player_id"] == pid]
            if not p_match.empty:
                squad_players.append(p_match.iloc[0].to_dict())
            else:
                squad_players.append({"player_id": pid, "price": 5.0, "position": "MID"})

        sim_res = simulate_transfer_combination(
            current_squad=squad_players,
            transfers_out_pids=req.transfers_out,
            transfers_in_pids=req.transfers_in,
            bank=req.bank,
            free_transfers=req.free_transfers,
            predictions_df=preds,
            target_gw=gw,
        )
        return sim_res
    except Exception as e:
        logger.error("Error simulating transfers: %s", e)
        raise HTTPException(status_code=500, detail=str(e))
