"""AI Machine Learning Model Lab view for FPL Analyst dashboard.

Features:
- Configurable model architectures (LightGBM, Random Forest, XGBoost, Baseline)
- Hyperparameter tuning and feature selection
- Completed historical Gameweek range selection (strict anti-leakage guarantee)
- Intelligent caching (instant load of cached results, cache match preview)
- Model versioning, experiment registry, and side-by-side comparison
- Rich Plotly visualizations: feature importance, actual vs predicted, residuals, top players
- Model promotion to active production checkpoint
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from fpl_analyst.app.components.api_client import fetch_api, post_api
from fpl_analyst.utils.helpers import resolve_current_gameweek


def render_model_lab_view(selected_gw: Optional[int] = None) -> None:
    """Render comprehensive ML Model Experimentation Platform interface."""
    if selected_gw is None:
        gw_data = fetch_api("gameweeks") or {}
        selected_gw = resolve_current_gameweek(gw_data.get("gameweeks", []))
    st.title(f"⚙️ AI Machine Learning Model Lab (GW{selected_gw})")
    st.markdown(
        "Production ML Experimentation Platform: **Chronological Cross-Validation**, "
        "**Intelligent Caching**, **Model Versioning**, and **Anti-Leakage Backtesting**."
    )

    # 1. Fetch System Status & Completed Gameweeks
    status_data = fetch_api("model/status") or {}
    gw_info = fetch_api("model/gameweeks/completed") or {}
    features_info = fetch_api("model/features") or {}

    completed_gws = gw_info.get("completed_gameweeks", [1])
    min_comp_gw = gw_info.get("min_completed_gw", 1)
    max_comp_gw = gw_info.get("max_completed_gw", max(completed_gws) if completed_gws else 1)

    active_model = (
        status_data.get("active_model_architecture")
        or (status_data.get("active_model_name", "None").replace("Predictor", "") if status_data else "None")
    )
    active_ver = status_data.get("active_model_version") or "Production"
    active_err = status_data.get("model_error")
    recent_exps = status_data.get("recent_experiments", [])

    # Top Status Bar
    col_sb1, col_sb2, col_sb3, col_sb4 = st.columns(4)
    with col_sb1:
        model_sub = f"Version: {active_ver}" if not active_err else "⚠️ Checkpoint Error"
        st.metric("Production Active Model", active_model, help=model_sub)
    with col_sb2:
        st.metric("Completed Historical Range", f"GW{min_comp_gw} – GW{max_comp_gw}")
    with col_sb3:
        target_gw_display = selected_gw if selected_gw is not None else (max_comp_gw + 1)
        st.metric("Target Prediction GW", f"GW{target_gw_display}", help=f"Next uncompleted GW: GW{max_comp_gw + 1} 🔒")
    with col_sb4:
        st.metric("Logged Experiments", len(recent_exps))

    if active_err:
        st.warning(f"⚠️ **Active Model Error**: {active_err}")

    st.markdown("---")

    # Navigation Tabs
    tab_train, tab_registry, tab_methodology = st.tabs([
        "🧪 Train & Backtest Experiment",
        "📊 Experiment Registry & Comparison",
        "🛡️ ML Governance & Anti-Leakage",
    ])

    with tab_train:
        _render_training_tab(
            min_comp_gw=min_comp_gw,
            max_comp_gw=max_comp_gw,
            features_info=features_info,
        )

    with tab_registry:
        _render_registry_tab()

    with tab_methodology:
        _render_methodology_tab(max_comp_gw=max_comp_gw)


def _render_training_tab(
    min_comp_gw: int,
    max_comp_gw: int,
    features_info: Dict[str, Any],
) -> None:
    """Render experiment configuration and execution tab."""
    all_features = features_info.get("all_features", [])
    feature_groups = features_info.get("feature_groups", {})

    st.subheader("1. Completed Gameweek Historical Window (Auto-Selected)")
    st.info(
        f"🔒 **Anti-Leakage Restriction:** Training and backtesting automatically use the most recent "
        f"completed historical gameweeks (**GW{min_comp_gw} to GW{max_comp_gw}**). Future gameweeks "
        f"(GW{max_comp_gw + 1}+) are never included to eliminate data leakage."
    )
    gw_span = (min_comp_gw, max_comp_gw)
    st.caption(f"Training & evaluation window: **GW{min_comp_gw} – GW{max_comp_gw}**")

    st.markdown("---")
    st.subheader("2. Model Architecture & Hyperparameter Tuning")
    col_arch, col_hp = st.columns([1, 2])

    with col_arch:
        arch = st.selectbox(
            "Model Architecture",
            ["LightGBM", "Random Forest", "XGBoost", "Baseline"],
            help="Choose the machine learning algorithm to train and evaluate.",
        )

    hyperparameters: Dict[str, Any] = {}
    with col_hp:
        with st.expander("⚙️ Configure Hyperparameters", expanded=True):
            if arch == "LightGBM":
                hp_c1, hp_c2 = st.columns(2)
                with hp_c1:
                    n_estimators = st.slider("n_estimators", 30, 400, 150, step=10)
                    max_depth = st.slider("max_depth", 3, 12, 6)
                with hp_c2:
                    learning_rate = st.select_slider(
                        "learning_rate",
                        options=[0.01, 0.03, 0.05, 0.08, 0.1, 0.15, 0.2],
                        value=0.08,
                    )
                    num_leaves = st.slider("num_leaves", 15, 63, 31)
                hyperparameters = {
                    "n_estimators": n_estimators,
                    "max_depth": max_depth,
                    "learning_rate": learning_rate,
                    "num_leaves": num_leaves,
                }
            elif arch == "Random Forest":
                hp_c1, hp_c2 = st.columns(2)
                with hp_c1:
                    n_estimators = st.slider("n_estimators", 30, 300, 100, step=10)
                    max_depth = st.slider("max_depth", 3, 15, 8)
                with hp_c2:
                    min_samples_leaf = st.slider("min_samples_leaf", 1, 10, 5)
                hyperparameters = {
                    "n_estimators": n_estimators,
                    "max_depth": max_depth,
                    "min_samples_leaf": min_samples_leaf,
                }
            elif arch == "XGBoost":
                hp_c1, hp_c2 = st.columns(2)
                with hp_c1:
                    n_estimators = st.slider("n_estimators", 30, 300, 100, step=10)
                    max_depth = st.slider("max_depth", 3, 10, 5)
                with hp_c2:
                    learning_rate = st.select_slider(
                        "learning_rate",
                        options=[0.01, 0.03, 0.05, 0.08, 0.1, 0.15, 0.2],
                        value=0.08,
                    )
                hyperparameters = {
                    "n_estimators": n_estimators,
                    "max_depth": max_depth,
                    "learning_rate": learning_rate,
                }
            else:
                st.write("Baseline predictor uses weighted historical form adjustments.")
                hyperparameters = {}

    st.markdown("---")
    st.subheader("3. Feature Selection & Engineering")
    preset_choice = st.radio(
        "Feature Set Preset",
        ["All Features (37)", "Core Predictive Features (15)", "Form & Minutes Only (12)", "Custom Selection"],
        horizontal=True,
    )

    selected_features: List[str] = []
    if preset_choice == "All Features (37)":
        selected_features = list(all_features)
    elif preset_choice == "Core Predictive Features (15)":
        selected_features = [
            "form_3gw", "form_5gw", "avg_points_5", "avg_minutes_5", "xG_per90", "xA_per90",
            "is_home_next", "fixture_difficulty_next_1", "fixture_difficulty_avg_next_3",
            "team_strength_attack", "team_strength_defence", "opp_strength_defence",
            "ownership_pct", "value_score", "price"
        ]
    elif preset_choice == "Form & Minutes Only (12)":
        selected_features = [
            "form_3gw", "form_5gw", "form_10gw", "avg_points_3", "avg_points_5",
            "avg_minutes_3", "avg_minutes_5", "minutes_pct", "availability",
            "home_avg_points", "away_avg_points", "price"
        ]
    else:
        with st.expander("🛠️ Custom Feature Column Selection", expanded=True):
            custom_selected = []
            for group_name, feats in feature_groups.items():
                st.markdown(f"**{group_name}**")
                cols = st.columns(4)
                for idx, feat in enumerate(feats):
                    with cols[idx % 4]:
                        if st.checkbox(feat, value=True, key=f"feat_{feat}"):
                            custom_selected.append(feat)
            selected_features = custom_selected if custom_selected else list(all_features)

    st.caption(f"Active Features: **{len(selected_features)}** of {len(all_features)} columns selected.")

    # 4. Intelligent Caching Live Detection
    st.markdown("---")
    st.subheader("4. Intelligent Cache Detection & Run")

    # Check cache status live
    match_payload = {
        "model_type": arch.lower(),
        "min_gw": gw_span[0],
        "max_gw": gw_span[1],
        "hyperparameters": hyperparameters,
        "features": selected_features,
    }
    match_res = post_api("model/experiments/match", match_payload)
    is_cached_match = match_res.get("is_cached", False) if match_res else False
    cached_exp = match_res.get("cached_experiment") if match_res else None

    col_cache_status, col_force = st.columns([3, 1])
    with col_cache_status:
        if is_cached_match and cached_exp:
            exp_metrics = cached_exp.get("metrics", {})
            st.success(
                f"⚡ **Intelligent Cache HIT:** A verified experiment matching this configuration already exists! "
                f"(**{cached_exp.get('version')}** | MAE: `{exp_metrics.get('mae', 0.0):.3f}` | "
                f"RankCorr: `{exp_metrics.get('rank_correlation', 0.0):.3f}` | "
                f"Top-25 Acc: `{exp_metrics.get('top_player_accuracy', exp_metrics.get('precision_at_k', 0.0)):.1%}`). "
                f"Executing will instantly load cached results without redundant retraining."
            )
        else:
            st.info(
                "🆕 **New Experiment Configuration:** No matching cached run found. "
                "Executing will run chronological cross-validation, train model, and persist checkpoint to registry."
            )

    with col_force:
        force_retrain = st.checkbox(
            "Force Retrain",
            value=False,
            help="Bypass intelligent cache and force complete model re-training and evaluation.",
        )

    col_btn, col_name = st.columns([1, 2])
    with col_name:
        custom_run_name = st.text_input(
            "Experiment Run Name (Optional)",
            value="",
            placeholder=f"{arch}_GW{gw_span[0]}-{gw_span[1]}",
        )
    with col_btn:
        st.write("")
        st.write("")
        run_btn = st.button("🚀 Run Experiment / Load Results", type="primary", use_container_width=True)

    if run_btn:
        with st.spinner("Executing experiment with chronological validation..."):
            train_payload = {
                "model_type": arch.lower(),
                "min_gw": gw_span[0],
                "max_gw": gw_span[1],
                "hyperparameters": hyperparameters,
                "features": selected_features,
                "force_retrain": force_retrain,
                "run_name": custom_run_name if custom_run_name.strip() else None,
            }
            res = post_api("model/train", train_payload)

            if res and res.get("status") == "success":
                st.session_state["last_experiment_result"] = res
            else:
                err_msg = res.get("detail", "Execution could not be completed.") if res else "Backend communication error."
                st.error(f"Execution Error: {err_msg}")

    # Display Experiment Results if available in session state
    last_res = st.session_state.get("last_experiment_result")
    if last_res:
        _render_experiment_results(last_res)


def _render_experiment_results(res: Dict[str, Any]) -> None:
    """Render comprehensive experiment evaluation results and charts."""
    is_cached = res.get("cached", False)
    exp = res.get("experiment", {})
    metrics = res.get("metrics", {})
    feat_imp = res.get("feature_importance", {})
    preds_sample = res.get("predictions_sample", [])

    st.markdown("---")
    st.subheader("Experiment Evaluation Results")

    # Cache distinction badge
    if is_cached:
        st.success(
            f"⚡ **LOADED FROM INTELLIGENT CACHE** — Model Version: `{exp.get('version')}` | "
            f"Run ID: `{exp.get('experiment_id')}` | Original Date: `{exp.get('created_at', '')[:19]}` "
            f"(Zero duplicate compute / avoided retraining)"
        )
    else:
        st.success(
            f"🚀 **NEW EXPERIMENT TRAINED & PERSISTED** — Model Version: `{exp.get('version')}` | "
            f"Run ID: `{exp.get('experiment_id')}` | Checkpoint saved to disk."
        )

    # Core Evaluation Metrics
    st.markdown("##### 📈 Regression & Overall Ranking Quality")
    m_col1, m_col2, m_col3, m_col4 = st.columns(4)
    with m_col1:
        st.metric("MAE (Mean Absolute Error)", f"{metrics.get('mae', 0.0):.3f}")
    with m_col2:
        st.metric("RMSE (Root Mean Square)", f"{metrics.get('rmse', 0.0):.3f}")
    with m_col3:
        st.metric("R² (Explained Variance)", f"{metrics.get('r2', 0.0):.3f}")
    with m_col4:
        st.metric("Spearman Rank Correlation", f"{metrics.get('rank_correlation', 0.0):.3f}")

    st.markdown("##### 🏆 Top-Player Prediction Accuracy")
    t_col1, t_col2, t_col3, t_col4 = st.columns(4)
    top_acc = metrics.get("top_player_accuracy", metrics.get("precision_at_k", 0.0))
    top_cap = metrics.get("top_k_capture_rate", 0.0)
    top_mae = metrics.get("top_player_mae", 0.0)
    p_corr = metrics.get("pearson_correlation", 0.0)

    with t_col1:
        st.metric("Top Player Overlap Accuracy", f"{top_acc:.1%}", help="Precision of model picking actual top-ranking players.")
    with t_col2:
        st.metric("Top Points Capture Rate", f"{top_cap:.1%}", help="Points earned by predicted top players vs theoretically optimal picks.")
    with t_col3:
        st.metric("Top Scorer Specific MAE", f"{top_mae:.3f}", help="Prediction error specifically on high-scoring players.")
    with t_col4:
        st.metric("Pearson Correlation (r)", f"{p_corr:.3f}", help="Linear correlation between predicted and actual fantasy points.")

    # Visualizations
    st.markdown("---")
    st.subheader("Experiment Visualizations")

    viz_tab1, viz_tab2, viz_tab3, viz_tab4 = st.tabs([
        "📊 Feature Importance",
        "🎯 Actual vs Predicted",
        "📉 Error Residual Distribution",
        "📋 Top Player Backtest Table",
    ])

    with viz_tab1:
        if feat_imp:
            sorted_feats = sorted(feat_imp.items(), key=lambda x: x[1], reverse=True)[:15]
            fi_df = pd.DataFrame(sorted_feats, columns=["Feature", "Importance Score"]).sort_values("Importance Score", ascending=True)
            fig_fi = px.bar(
                fi_df,
                x="Importance Score",
                y="Feature",
                orientation="h",
                title=f"Top 15 Predictive Features ({exp.get('model_type')})",
                color="Importance Score",
                color_continuous_scale="Viridis",
            )
            fig_fi.update_layout(height=450, margin=dict(l=10, r=10, t=40, b=10))
            st.plotly_chart(fig_fi, use_container_width=True)
        else:
            st.info("Feature importance not applicable or uniform for this model type.")

    with viz_tab2:
        if preds_sample:
            p_df = pd.DataFrame(preds_sample)
            fig_scatter = px.scatter(
                p_df,
                x="actual",
                y="predicted",
                color="position" if "position" in p_df.columns else None,
                hover_data=["web_name", "team", "gameweek"],
                title="Validation Actual vs. Predicted Points",
                labels={"actual": "Actual FPL Points", "predicted": "Predicted Points"},
            )
            # Add identity y=x line
            max_val = max(float(p_df["actual"].max()), float(p_df["predicted"].max())) + 2
            fig_scatter.add_trace(
                go.Scatter(
                    x=[0, max_val],
                    y=[0, max_val],
                    mode="lines",
                    name="Ideal (y=x)",
                    line=dict(color="red", dash="dash"),
                )
            )
            fig_scatter.update_layout(height=450, margin=dict(l=10, r=10, t=40, b=10))
            st.plotly_chart(fig_scatter, use_container_width=True)
        else:
            st.info("Validation predictions sample unavailable.")

    with viz_tab3:
        if preds_sample:
            p_df = pd.DataFrame(preds_sample)
            fig_hist = px.histogram(
                p_df,
                x="residual",
                nbins=30,
                title="Residual Error Distribution (Predicted - Actual)",
                labels={"residual": "Prediction Residual (Points)"},
                color_discrete_sequence=["#2b83ba"],
            )
            fig_hist.add_vline(x=0, line_dash="dash", line_color="red", annotation_text="Zero Error")
            fig_hist.update_layout(height=400, margin=dict(l=10, r=10, t=40, b=10))
            st.plotly_chart(fig_hist, use_container_width=True)
        else:
            st.info("Residual data unavailable.")

    with viz_tab4:
        if preds_sample:
            p_df = pd.DataFrame(preds_sample)
            display_cols = ["web_name", "team", "position", "gameweek", "actual", "predicted", "residual"]
            cols_to_use = [c for c in display_cols if c in p_df.columns]
            st.dataframe(
                p_df[cols_to_use].sort_values("actual", ascending=False).head(25),
                use_container_width=True,
                height=350,
            )
        else:
            st.info("No player records available.")

    # Model Promotion
    exp_id = exp.get("experiment_id")
    if exp_id:
        st.markdown("---")
        col_act1, col_act2 = st.columns([2, 1])
        with col_act1:
            st.write(f"Deploy **{exp.get('model_type')} ({exp.get('version')})** as the live system forecasting model.")
        with col_act2:
            if st.button("⭐ Promote to Production Active Model", key=f"act_{exp_id}", type="secondary"):
                act_res = post_api(f"model/experiments/{exp_id}/activate", {})
                if act_res and act_res.get("status") == "success":
                    st.success("🎉 Model checkpoint successfully promoted to active production model!")
                    st.rerun()


def _render_registry_tab() -> None:
    """Render experiment history registry and side-by-side comparison."""
    st.subheader("Experiment Version Registry")
    exps_data = fetch_api("model/experiments", {"limit": 100}) or {}
    experiments = exps_data.get("experiments", [])

    if not experiments:
        st.info("No experiments recorded yet in the registry. Train a model in the first tab to begin logging experiments.")
        return

    # Build summary dataframe
    rows = []
    for exp in experiments:
        m = exp.get("metrics", {})
        rows.append({
            "Experiment ID": exp.get("experiment_id"),
            "Version": exp.get("version"),
            "Run Name": exp.get("run_name"),
            "Architecture": exp.get("model_type"),
            "Gameweeks": f"GW{exp.get('min_gw')}-{exp.get('max_gw')}",
            "Features": exp.get("n_features", len(exp.get("features", []))),
            "MAE": round(float(m.get("mae", 0.0)), 3),
            "RMSE": round(float(m.get("rmse", 0.0)), 3),
            "R²": round(float(m.get("r2", 0.0)), 3),
            "Rank Corr": round(float(m.get("rank_correlation", 0.0)), 3),
            "Top-Player Acc": f"{float(m.get('top_player_accuracy', m.get('precision_at_k', 0.0))):.1%}",
            "Active": "⭐ Active" if exp.get("is_active") else "—",
            "Created": str(exp.get("created_at", ""))[:19],
        })

    reg_df = pd.DataFrame(rows)
    st.dataframe(reg_df, use_container_width=True, height=280)

    # Production Model Deployment Control
    st.markdown("---")
    st.subheader("⚡ Deploy Production Model Checkpoint")
    col_p1, col_p2 = st.columns([3, 1])
    with col_p1:
        exp_deploy_options = {
            f"{e['version']} - {e['model_type']} ({e['experiment_id']}) {'[ACTIVE]' if e.get('is_active') else ''}": e["experiment_id"]
            for e in experiments
        }
        selected_for_prod = st.selectbox(
            "Select experiment checkpoint to deploy as production model:",
            options=list(exp_deploy_options.keys()),
            help="Immediately activates this model, updates production metadata, and flushes all downstream prediction caches.",
        )
    with col_p2:
        st.write("")
        st.write("")
        if st.button("🚀 Deploy Selected Model", key="deploy_prod_model", type="secondary"):
            target_exp_id = exp_deploy_options[selected_for_prod]
            act_res = post_api(f"model/experiments/{target_exp_id}/activate", {})
            if act_res and act_res.get("status") == "success":
                st.success("🎉 Production model switched successfully! Caches invalidated.")
                st.rerun()

    st.markdown("---")
    st.subheader("Side-by-Side Model Comparison")
    exp_choices = {f"{e['version']} - {e['model_type']} ({e['experiment_id']})": e["experiment_id"] for e in experiments}
    selected_labels = st.multiselect(
        "Select 2 to 4 experiments to compare:",
        options=list(exp_choices.keys()),
        default=list(exp_choices.keys())[:min(3, len(exp_choices))],
    )

    if len(selected_labels) >= 2:
        selected_ids = [exp_choices[label] for label in selected_labels]
        comp_data = fetch_api("model/experiments/compare", {"ids": ",".join(selected_ids)}) or {}
        comp_table = comp_data.get("comparison_table", [])

        if comp_table:
            c_df = pd.DataFrame(comp_table)
            display_c_df = c_df[[
                "version", "model_type", "gameweeks", "num_features",
                "mae", "rmse", "r2", "rank_correlation", "top_player_accuracy", "capture_rate", "is_active"
            ]].copy()
            st.dataframe(display_c_df, use_container_width=True)

            # Metric Comparison Bar Chart
            fig_comp = px.bar(
                c_df,
                x="version",
                y=["mae", "rmse", "rank_correlation"],
                barmode="group",
                title="Model Performance Metrics Comparison",
                labels={"value": "Score", "variable": "Metric", "version": "Experiment Version"},
            )
            fig_comp.update_layout(height=400, margin=dict(l=10, r=10, t=40, b=10))
            st.plotly_chart(fig_comp, use_container_width=True)
    elif len(selected_labels) == 1:
        st.caption("Select at least 2 models above to render the comparison matrix.")


def _render_methodology_tab(max_comp_gw: int) -> None:
    """Render ML governance, anti-leakage principles, and evaluation methodology."""
    st.subheader("ML Experimentation & Governance Protocol")

    st.markdown(
        f"""
        ### 1. Strict Anti-Leakage Protocol
        - **Completed Gameweeks Only:** Training, backtesting, and evaluation are strictly limited to completed Gameweeks (**GW1 to GW{max_comp_gw}**).
        - **Future Gameweeks Locked:** Unplayed gameweeks (GW{max_comp_gw + 1} and beyond) are barred from model evaluation datasets to guarantee zero target leakage.
        - **Feature Lagging:** Every player feature at target gameweek $t$ is strictly computed using statistics accumulated up to round $t-1$.

        ### 2. Chronological Expanding-Window Cross-Validation
        - Conventional random k-fold cross-validation is **invalid for time-series and sports forecasting** because it trains on future matches to predict past matches.
        - The Model Lab employs **chronological expanding-window validation**:
          - **Fold 1:** Train on $\text{{GW}} < 4$, Evaluate on $\text{{GW}} 4$
          - **Fold 2:** Train on $\text{{GW}} < 6$, Evaluate on $\text{{GW}} 6$
          - **Fold $k$:** Train on $\text{{GW}} < t$, Evaluate on $\text{{GW}} t$

        ### 3. Intelligent Caching Engine
        - **Deterministic SHA-256 Fingerprinting:** Every experiment configuration generates a hash signature combining:
          1. Architecture (`model_type`)
          2. Canonical Hyperparameters
          3. Sorted Selected Feature Columns
          4. Historical Gameweek Span (`min_gw`, `max_gw`)
          5. Data Version Fingerprint (detects underlying database refreshes)
        - **Zero Duplicate Compute:** If an identical experiment signature exists, results and checkpoint weights are instantly retrieved in `< 100ms`.
        - **Automatic Invalidation:** When new gameweeks finish or `/data/refresh` is executed, the data version updates, invalidating stale cache keys.

        ### 4. Evaluation Metrics Reference
        | Metric | Description | Optimal Direction |
        |---|---|---|
        | **MAE** | Mean Absolute Error on predicted points | Lower is better |
        | **RMSE** | Root Mean Squared Error (penalizes large outlier misses) | Lower is better |
        | **R²** | Coefficient of Determination / Explained Variance | Higher is better (max 1.0) |
        | **Spearman Rank Corr** | Rank-order monotonic correlation across players | Higher is better (-1 to +1) |
        | **Top-Player Accuracy** | Precision@25 of model in picking actual top 25 performers | Higher is better (0 to 100%) |
        | **Capture Rate** | Sum of actual points of picked top-25 vs optimal top-25 | Higher is better (max 100%) |
        | **Top-Player MAE** | Prediction error specifically among high scorers | Lower is better |
        """
    )
