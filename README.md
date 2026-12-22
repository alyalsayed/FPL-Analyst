# ⚽ FPL Analyst — AI-Powered Fantasy Premier League Decision Support System

[![Python 3.12+](https://img.shields.io/badge/Python-3.12%2B-blue.svg?logo=python&logoColor=white)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.162%2B-009688.svg?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.67%2B-FF4B4B.svg?logo=streamlit&logoColor=white)](https://streamlit.io/)
[![XGBoost](https://img.shields.io/badge/XGBoost-3.4%2B-orange.svg)](https://xgboost.readthedocs.io/)
[![LightGBM](https://img.shields.io/badge/LightGBM-4.7%2B-brightgreen.svg)](https://lightgbm.readthedocs.io/)
[![PuLP](https://img.shields.io/badge/Optimization-PuLP%20(CBC)-yellow.svg)](https://coin-or.github.io/pulp/)
![Tests Passing](https://img.shields.io/badge/Tests-128%20Passed-success.svg)
[![License: MIT](https://img.shields.io/badge/License-MIT-purple.svg)](LICENSE)

An enterprise-grade, end-to-end **Fantasy Premier League (FPL) Decision Support & Optimization System**. 

The platform ingests live telemetry from the official Premier League API and Understat, engineers rolling multi-gameweek features strictly devoid of temporal data leakage, trains and versions machine learning models (LightGBM, XGBoost, Random Forest), solves NP-hard squad optimization problems using Integer Linear Programming (PuLP), conducts 10,000-iteration Monte Carlo captaincy simulations, and plans multi-horizon transfers using beam search.

---

## 📑 Table of Contents

1. [Key Highlights & Architectural Highlights](#-key-highlights)
2. [Core Decision Engines & Features](#-core-decision-engines--features)
3. [System Architecture & Data Flow](#-system-architecture--data-flow)
4. [Technology Stack](#-technology-stack)
5. [Project Structure](#-project-structure)
6. [Installation & Setup](#-installation--setup)
7. [Configuration & Environment Variables](#-configuration--environment-variables)
8. [Running the Application](#-running-the-application)
9. [Data Pipeline & Caching Strategy](#-data-pipeline--caching-strategy)
10. [Machine Learning & Feature Engineering](#-machine-learning--feature-engineering)
11. [Mathematical Optimization & Algorithms](#-mathematical-optimization--algorithms)
12. [API Reference & Example Payloads](#-api-reference--example-payloads)
13. [Testing & Verification](#-testing--verification)
14. [Docker Deployment](#-docker-deployment)
15. [Known Limitations & Roadmap](#-known-limitations--roadmap)
16. [License](#-license)

---

## 🌟 Key Highlights

- **Strict Temporal Integrity (No Data Leakage)**: Training datasets and feature matrices enforce strict chronological boundaries: Gameweek $N$ predictions and features exclusively consume historical data from Gameweeks $< N$.
- **Dual-Tier High-Performance Caching**: Employs canonical parameter normalization, a microsecond Tier 1 in-memory client cache ($< 0.01\text{ ms}$ warm latency), FileCache with configurable TTLs, and service-level analytical caching.
- **Integer Linear Programming (ILP)**: Formal mathematical squad solver ensuring exact compliance with the £100m budget, 15-man position quotas, and 3-player club limits.
- **Multi-Gameweek Beam Search Transfer Planner**: Evaluates transfer timings, rolled free transfers, and hit costs over 5 and 10-gameweek planning horizons across Optimal, Patient, and Aggressive strategic profiles.
- **Monte Carlo Captaincy Distributions**: Simulates 10,000 match outcomes per candidate to evaluate floor, ceiling, return probability ($\ge 5$ pts), and haul probability ($\ge 10$ pts).
- **Interactive Pitch Tactics & What-If Studio**: Synchronizes live manager squads via FPL Manager ID, analyzes 7 valid formations, flags health/rotation risks, and calculates real-time delta expected points (xP) for custom lineups.
- **AI Model Experimentation Lab**: Complete MLflow-style registry tracking experiment runs, model versioning (`v1.0.0`, `v1.1.0`), SHA-256 configuration hashing, intelligent training caching, and one-click production promotion.
- **Fault-Tolerant Dual-Execution Modes**: The Streamlit frontend connects seamlessly to the FastAPI REST backend, with automatic, non-blocking fallback to embedded service execution when running standalone or offline.

---

## 🎯 Core Decision Engines & Features

### 1. ⚽ Gameweek Analytics Command Center
- Dynamic deadline countdown with status indicators (Next, Current, Finished).
- Fixture schedule analysis flagging Blank Gameweeks (0 matches), Reduced Schedules, and Double Gameweeks.
- Active production model architecture badge with version tracking and error provenance.
- 5-match Fixture Difficulty Rating (FDR) run matrix across all 20 clubs.

### 2. 👕 My Squad Analytics & Pitch Tactics
- **Live Visual Pitch**: Manager squad rendered on an interactive SVG pitch with starters, ordered bench, and vice/captain badges.
- **Optimal Starting XI Engine**: Recommends the highest projected points lineup adhering to valid FPL formations (`3-5-2`, `3-4-3`, `4-3-3`, `4-4-2`, `4-5-1`, `5-3-2`, `5-4-1`).
- **Squad Health Matrix**: Categorizes availability concerns into Critical (Ruled Out / Suspended / 0% chance), Amber Warnings (Doubtful / Flags), and Rotation Risks.
- **What-If Scenario Simulator**: Test alternative captain picks, bench orders, or starter swaps with instant feedback on delta xP vs current and optimal configurations.

### 3. 🔄 Intelligent Transfer Recommendation Engine
- **Squad Diagnostics**: Urgent problem detection based on red flags, fixture cliffs (FDR $\ge 3.8$), and ice-cold form ($< 2.0$ PPG).
- **Single Replacement Matching**: Position-matched, budget-compliant candidates evaluated across 1, 3, and 5-GW expected points with transfer hit payback classification (Instant, Medium-Term, Long-Term, or Speculative).
- **Dual Transfer Combinations**: Identifies synergistic 2-player swap pairs (e.g. Downgrade Enabler + Premium Upgrade).
- **Multi-GW Transfer Planner**: Evaluates whether to burn, roll, or bank free transfers across 5 or 10-gameweek horizons using beam search.
- **Market Transfer Radar**: Ranks game-wide top transfer-in targets, position leaders, and budget enablers (DEF $\le £4.7\text{m}$, MID/FWD $\le £5.6\text{m}$).
- **Historical Transfer Backtest**: Benchmarks Model xP recommendations against 3-GW Form and Hold strategies over past gameweeks.

### 4. 👑 Captaincy Decision Engine
- **Monte Carlo Simulation**: 10,000 simulated iterations incorporating xP, ceiling multipliers, penalty duty, home advantage, and expected minutes.
- **4 Strategic Archetypes**:
  - 🏆 **Best Overall**: Highest expected points balance.
  - 🛡️ **Safest Pick**: Highest return probability ($\ge 5$ pts) and lowest volatility.
  - ⚡ **Best Differential**: High-ceiling pick under 15% ownership.
  - 🚀 **Highest Upside**: Maximum 95th-percentile simulated ceiling.
- **Historical Captaincy Backtest**: Evaluates Model xP captain choices against Form, Ownership, and Theoretical Maximums.

### 5. 🎯 Pitch-Zone Goal Distribution & Targeting Radar
- 6-zone spatial pitch taxonomy: Left, Center, Right across Penalty Area, 6-Yard Box, and Outside Box.
- Scored vs Conceded zone breakdown with venue filtering (All, Home, Away).
- League-wide defensive targeting radar identifying defensive channel vulnerabilities.

### 6. 🧪 AI Machine Learning Model Lab
- **Strict Historical Boundaries**: Select only completed historical gameweeks (GW1 to current); future gameweeks are strictly disallowed to prevent target leakage.
- **Supported Architectures**: LightGBM, XGBoost, Random Forest, and Baseline Form Heuristic.
- **Intelligent Caching**: SHA-256 config hashing detects identical hyperparameters, feature sets, gameweek windows, and data fingerprints, returning cached results in $< 1\text{ ms}$.
- **Comprehensive Evaluation**: MAE, RMSE, $R^2$, Spearman rank correlation, Pearson correlation, Top-10 / Top-20 accuracy, and feature importance bar charts.
- **One-Click Promotion**: Instantly switch the active production model across the entire application and invalidate dependent prediction caches.

---

## 🏗️ System Architecture & Data Flow

```mermaid
flowchart TD
    subgraph DataSources ["External Data Sources"]
        FPL_API["Official FPL API\n(bootstrap-static, fixtures, picks)"]
        Understat["Understat Scraper\n(xG, xA, npxG, shots, key passes)"]
    end

    subgraph IngestionLayer ["Ingestion & Caching Tier"]
        FC["FileCache (TTL JSON Cache)"]
        SQLite_DB[("Local Storage\nSQLite / PostgreSQL")]
        ClientMem["Tier 1 Client In-Memory Cache\n(< 0.01ms warm response)"]
    end

    subgraph FeaturePipeline ["Feature Engineering (Zero Leakage)"]
        LagEngine["Rolling Windows (3, 5, 10 GWs)\nForm, Minutes, xG/90, xA/90, FDR"]
        DataValidator["Schema Validation\nNaN/Inf Sanitization"]
    end

    subgraph MLLab ["Machine Learning Lab & Registry"]
        Trainer["Chronological Model Trainer"]
        ExpReg["Experiment Registry & Checkpoints\n(saved_models/best_model.joblib)"]
        Evaluator["Metrics Evaluator\n(MAE, RMSE, R², Spearman, Top-10)"]
    end

    subgraph OptimizationEngine ["Analytical & Optimization Engine"]
        PuLP_Solver["Integer Linear Programming\n(15-Man Squad & Budget Limits)"]
        Lineup_Opt["Lineup & Formation Solver\n(7 Formations & Bench Ordering)"]
        Transfer_Planner["Multi-GW Beam Search Planner\n(5 & 10 GW Horizons)"]
        MonteCarlo["Captaincy Monte Carlo Engine\n(10,000 Iteration Distribution)"]
    end

    subgraph ServiceLayer ["Service Layer (Facade Architecture)"]
        FPLService["FPLService (Unified Facade)"]
        S_Model["ModelRegistryService"]
        S_Squad["SquadService"]
        S_Cap["CaptaincyService"]
        S_Tx["TransferService"]
        S_Over["OverviewService"]
        S_Goal["GoalDistributionService"]
    end

    subgraph DeliveryLayer ["Application & Delivery Layer"]
        FastAPI_App["FastAPI REST Backend\n(http://localhost:8000/docs)"]
        Streamlit_UI["Streamlit Dashboard\n(http://localhost:8501)"]
    end

    FPL_API --> FC --> SQLite_DB
    Understat --> FC --> SQLite_DB
    SQLite_DB --> LagEngine --> DataValidator
    DataValidator --> Trainer --> Evaluator --> ExpReg
    ExpReg --> FPLService
    FPLService --> S_Model & S_Squad & S_Cap & S_Tx & S_Over & S_Goal
    S_Tx --> PuLP_Solver & Transfer_Planner
    S_Squad --> Lineup_Opt
    S_Cap --> MonteCarlo
    FPLService --> FastAPI_App
    FastAPI_App --> ClientMem --> Streamlit_UI
    FPLService -. "Local Fallback" .-> ClientMem
```

---

## 💻 Technology Stack

| Category | Technology | Purpose |
| :--- | :--- | :--- |
| **Language** | Python 3.12+ | Core runtime platform |
| **Backend API** | FastAPI, Uvicorn, Pydantic v2 | High-performance asynchronous REST endpoints & schema validation |
| **Frontend UI** | Streamlit, Plotly Express/Graph Objects | Interactive data exploration, visual pitch diagrams, and charts |
| **Machine Learning** | LightGBM, XGBoost, Scikit-Learn | Gradient boosting and ensemble time-series regression models |
| **Optimization** | PuLP (Coin-OR CBC Solver) | Mixed-integer linear programming for budget and lineup optimization |
| **Data Processing** | Pandas, NumPy, SciPy | Vectorized transformations, rolling aggregations, and statistics |
| **Data Ingestion** | Requests, Aiohttp, BeautifulSoup4, Lxml | Official FPL API polling and Understat web scraping |
| **Database & ORM** | SQLAlchemy, SQLite, PostgreSQL | Relational persistence of players, teams, fixtures, and histories |
| **Model Persistence** | Joblib | Serialization and restoration of trained model checkpoints |
| **Testing** | Pytest, AnyIO | Unit, integration, and regression test suites |
| **Package Manager** | `uv` (Astral) | Ultra-fast Python virtual environment and dependency management |
| **Containerization** | Docker, Docker Compose | Multi-container production deployment |

---

## 📁 Project Structure

```
fpl_analyst/
├── README.md                      # Comprehensive system documentation
├── pyproject.toml                 # Package configuration and dependencies
├── requirements.txt               # Pinned package requirements
├── uv.lock                        # Deterministic dependency lockfile
├── .env.example                   # Environment configuration template
├── .env                           # Active environment settings (git-ignored)
├── config.py                      # Pydantic Settings and FPL game constants
├── database.py                    # SQLAlchemy ORM models and SQLite/Postgres engine
├── Dockerfile                     # Multi-stage production container definition
├── docker-compose.yml             # Orchestration for DB, API, and Dashboard
├── fpl_analyst.db                 # Default local SQLite database
│
├── api/                           # FastAPI backend layer
│   ├── __init__.py
│   ├── main.py                    # Server entrypoint and CORS/Lifespan setup
│   ├── routes.py                  # Unified router aggregator (backward-compatible)
│   ├── schemas.py                 # Centralized Pydantic request & response models
│   └── routers/                   # Modular domain sub-routers
│       ├── __init__.py
│       ├── general.py             # Health, players, teams, fixtures, FDR, refresh
│       ├── predictions.py         # Predictions, features, active model status
│       ├── transfers.py           # Squad ILP, replacements, combos, multi-GW plan
│       ├── squad.py               # Manager team, overview, lineup what-if
│       ├── captaincy.py           # Captains, differentials, captain backtest
│       ├── model_lab.py           # Experiment match, train, compare, activate
│       └── goal_distribution.py   # Pitch zone distributions & targeting radar
│
├── services/                      # Business logic service layer (Facade Pattern)
│   ├── __init__.py
│   ├── fpl_service.py             # Unified FPLService Facade
│   ├── model_registry_service.py  # Model lifecycle, training, and versioning
│   ├── squad_service.py           # Manager squad fetching and decision support
│   ├── captaincy_service.py       # Monte Carlo simulations and differentials
│   ├── transfer_service.py        # Market targets, dual combos, multi-GW planner
│   ├── goal_distribution_service.py # Goal distribution and pitch zone radar
│   └── overview_service.py        # Gameweek overview and FDR matrix
│
├── optimization/                  # Mathematical optimization & transfer algorithms
│   ├── __init__.py
│   ├── squad.py                   # PuLP Integer Linear Programming solver
│   ├── lineup.py                  # Optimal XI solver, 7-formation analysis, health
│   ├── multi_gw_planner.py        # Beam search multi-horizon transfer planner
│   └── transfers/                 # Modular transfer engine subpackage
│       ├── __init__.py
│       ├── projections.py         # 1/3/5-GW projections and fixture indexer
│       ├── diagnostics.py         # Squad urgency scoring and problem flags
│       ├── candidates.py          # Single replacement matching & hit payback
│       ├── simulation.py          # Transfer combo simulator & constraint checks
│       ├── market.py              # Market transfer radar (top buys, sells, enablers)
│       ├── combos.py              # Combinatorial 2-player upgrade/enabler search
│       └── backtest.py            # Historical Model xP vs Form vs Hold backtester
│
├── models/                        # Machine learning architectures & evaluation
│   ├── __init__.py
│   ├── base.py                    # BasePredictor abstract base class
│   ├── baseline.py                # Rolling form baseline predictor
│   ├── tree_models.py             # LightGBM, XGBoost, and Random Forest models
│   ├── trainer.py                 # Time-series training and experiment runner
│   ├── evaluator.py               # Regression and ranking metric evaluators
│   └── experiment.py              # ExperimentRegistry and metadata persistence
│
├── analysis/                      # Analytics & simulation engines
│   ├── __init__.py
│   ├── captaincy.py               # CaptaincyEngine and Monte Carlo simulator
│   ├── goal_distribution.py       # GoalDistributionAnalyzer
│   └── recommendations.py         # Human-readable report generator
│
├── preprocessing/                 # Data preparation & feature store
│   ├── __init__.py
│   ├── features.py                # Anti-leakage rolling feature calculations
│   └── validators.py              # Schema validations and data sanity checks
│
├── data/                          # Telemetry ingestion & caching
│   ├── __init__.py
│   ├── cache.py                   # FileCache implementation with TTL
│   ├── fpl_api.py                 # Official Premier League API client
│   ├── understat.py               # Understat scraper and entity matcher
│   └── goal_distribution_data.py  # Goal event provider and zone taxonomy
│
├── app/                           # Streamlit UI presentation layer
│   ├── __init__.py
│   ├── streamlit_app.py           # Streamlit entrypoint and sidebar navigation
│   ├── styles.py                  # Responsive CSS injection and cards
│   ├── components/                # Reusable UI widgets
│   │   ├── __init__.py
│   │   ├── api_client.py          # Dual-tier cache client with embedded fallback
│   │   └── pitch.py               # Visual football pitch component
│   └── views/                     # Dashboard view modules
│       ├── __init__.py
│       ├── overview.py            # Gameweek Analytics Command Center
│       ├── my_team.py             # My Squad Analytics & Pitch Tactics
│       ├── transfers.py           # Intelligent Transfer Recommendation Engine
│       ├── captains.py            # Captaincy Decision Engine
│       ├── goal_distribution.py   # Goal Distribution & Pitch Zone Radar
│       ├── model_lab.py           # AI Machine Learning Model Lab
│       ├── rankings.py            # Player rankings and value metrics
│       ├── differentials.py       # High-upside low-ownership gems
│       ├── injuries.py            # Injury and availability concerns
│       └── fixtures.py            # FDR matrix and fixture explorer
│
├── utils/                         # Centralized utilities
│   ├── __init__.py
│   └── helpers.py                 # Type-safe parsing (safe_float, safe_int, etc.)
│
├── tests/                         # Comprehensive automated test suite (128 tests)
│   ├── __init__.py
│   ├── test_api.py                # FastAPI REST endpoint integration tests
│   ├── test_caching.py            # Tier 1 in-memory and service caching tests
│   ├── test_model_consistency.py  # Model provenance and consistency tests
│   ├── test_model_lab.py          # Training restrictions and experiment registry
│   ├── test_lineup.py             # Formation solver and what-if simulation tests
│   ├── test_transfers.py          # Multi-GW planner, simulation, and backtest
│   ├── test_service.py            # FPLService facade business logic tests
│   ├── test_captaincy.py          # Monte Carlo distribution and archetype tests
│   ├── test_goal_distribution.py  # Spatial zone taxonomy and radar tests
│   ├── test_features.py           # Temporal leakage and feature presence tests
│   ├── test_data.py               # Ingestion client and FileCache tests
│   ├── test_optimization.py       # PuLP linear programming squad solver tests
│   └── test_models.py             # Predictor fit/predict and metrics tests
│
├── saved_models/                  # Model checkpoints and experiment metadata
│   ├── best_model.joblib          # Active production model artifact
│   └── experiments/               # Experiment run JSON manifests
│
├── cache/                         # Local HTTP/API JSON request cache
└── logs/                          # System log output
```

---

## ⚡ Installation & Setup

### Prerequisites
- **Python 3.12+**
- **Git**
- **uv** (recommended) or standard `pip`

### 1. Clone the Repository
```bash
git clone https://github.com/your-username/fpl-analyst.git
cd fpl_analyst
```

### 2. Environment Setup using `uv` (Recommended)
[Astral `uv`](https://github.com/astral-sh/uv) provides rapid environment synchronization:
```bash
# Automatically creates virtual environment and installs pinned dependencies
uv sync
```

Alternatively, with standard `venv` and `pip`:
```bash
python -m venv .venv

# On Linux/macOS:
source .venv/bin/activate
# On Windows (PowerShell):
.venv\Scripts\Activate.ps1

pip install -r requirements.txt
```

---

## ⚙️ Configuration & Environment Variables

Copy the template configuration file:
```bash
cp .env.example .env
```

### Environment Variable Reference

| Variable | Default Value | Description |
| :--- | :--- | :--- |
| `DATABASE_URL` | `sqlite:///./fpl_analyst.db` | SQLAlchemy connection URI (SQLite or PostgreSQL) |
| `FPL_BASE_URL` | `https://fantasy.premierleague.com/api` | Base URL for official FPL endpoints |
| `CACHE_DIR` | `./cache` | Directory path for local HTTP request cache files |
| `CACHE_TTL_SECONDS` | `3600` | Expiration TTL in seconds for disk file cache |
| `MODEL_DIR` | `./saved_models` | Directory for serialized models and experiment manifests |
| `LOG_LEVEL` | `INFO` | Logging threshold (`DEBUG`, `INFO`, `WARNING`, `ERROR`) |
| `API_BASE_URL` | `http://localhost:8000/api/v1` | URL accessed by the Streamlit frontend client |

---

## 🚀 Running the Application

The system can run as independent microservices (FastAPI backend + Streamlit frontend) or completely standalone.

### Option A: Running with FastAPI Backend & Streamlit Frontend

#### 1. Start the FastAPI REST Backend:
```bash
uv run uvicorn api.main:app --host 0.0.0.0 --port 8000 --reload
```
Interactive Swagger documentation will be available at: **[http://localhost:8000/docs](http://localhost:8000/docs)**.

#### 2. Start the Streamlit Dashboard (In a separate terminal):
```bash
uv run streamlit run app/streamlit_app.py
```
The dashboard will open automatically in your browser at: **[http://localhost:8501](http://localhost:8501)**.

### Option B: Standalone Dashboard (Embedded Mode)
If the FastAPI backend is not running, the Streamlit client detects backend offline status in $< 0.02\text{ ms}$ and automatically invokes local `FPLService` calculations directly without blocking:
```bash
uv run streamlit run app/streamlit_app.py
```

---

## 🔄 Data Pipeline & Caching Strategy

```
[Official FPL API]  ───┐
                       ├──► [FileCache JSON] ──► [SQLite / PostgreSQL] ──► [In-Memory Cache]
[Understat Scraper] ───┘
```

1. **Ingestion & Fuzzy Entity Resolution**:
   - Downloads `bootstrap-static`, `fixtures`, `element-summary/{id}`, and manager picks.
   - Scrapes Understat EPL player stats (xG, xA, npxG, shots, key passes).
   - Fuzzy name matching couples Understat statistical records to FPL player identifiers with team verification.
2. **Persistence**:
   - Ingested DataFrames are persisted into local tables (`players`, `teams`, `fixtures`, `gameweeks`, `player_history`) to prevent redundant external API calls.
3. **Dual-Tier High-Performance Caching**:
   - **Tier 1 (Client Memory)**: Dictionary-based in-memory cache storing warm API responses; renders page revisits in **0.007 ms**.
   - **Canonical Key Normalization**: Reordering of dictionary parameters resolves to identical cache keys.
   - **Analytical Service Caches**: Monte Carlo simulations, FDR runs, and feature matrices are cached until data refresh or production model switch.

---

## 🧠 Machine Learning & Feature Engineering

### 1. Leakage-Free Temporal Feature Store
For any target Gameweek $G$:
- **Rolling Windows**: 3, 5, and 10-gameweek rolling averages for `points`, `minutes`, `goals`, `assists`, `clean_sheets`, `bonus`, `bps`, and `ict_index`.
- **Venue Metrics**: `home_avg_points` vs `away_avg_points`.
- **Underlying Threat**: `xG_per90`, `xA_per90`, `npxG_per90`.
- **Fixture Difficulties**: `fixture_difficulty_next_1`, `fixture_difficulty_avg_next_3`, `fixture_difficulty_avg_next_5`.
- **Market & Financials**: `ownership_pct`, `transfers_balance_pct`, `value_score` ($\text{xP} / \text{Price}$).

### 2. Model Training & Evaluation
The system supports multiple models trained on chronological expanding windows:
- **LightGBM** (`LightGBMPredictor`): Gradient boosting with leaf-wise tree growth.
- **XGBoost** (`XGBoostPredictor`): Gradient boosting with depth-wise tree growth and regularization.
- **Random Forest** (`RandomForestPredictor`): Ensemble bagging regressor.
- **Baseline** (`BaselinePredictor`): Weighted recent form heuristic.

#### Evaluation Metrics:
- **Regression**: Mean Absolute Error (MAE), Root Mean Squared Error (RMSE), Coefficient of Determination ($R^2$).
- **Ranking Quality**: Spearman's Rank Correlation ($\rho$), Pearson Correlation ($r$).
- **Top-Tier Capture**: Precision and accuracy capturing top 10 and top 20 scorers in each gameweek.

---

## 📐 Mathematical Optimization & Algorithms

### 1. PuLP Integer Linear Programming (ILP) Squad Solver
Formulated as a 0-1 Integer Linear Program:

$$\max \sum_{i=1}^{N} x_i \cdot \text{xP}_i$$

Subject to:
1. **Squad Size**: $\sum_{i=1}^{N} x_i = 15$
2. **Budget**: $\sum_{i=1}^{N} x_i \cdot \text{price}_i \le \text{Budget}$
3. **Club Limits**: $\sum_{i \in \text{Club}_k} x_i \le 3 \quad \forall k \in [1, 20]$
4. **Position Quotas**:
   - Goalkeepers: $\sum_{i \in \text{GKP}} x_i = 2$
   - Defenders: $\sum_{i \in \text{DEF}} x_i = 5$
   - Midfielders: $\sum_{i \in \text{MID}} x_i = 5$
   - Forwards: $\sum_{i \in \text{FWD}} x_i = 3$

### 2. Multi-Gameweek Transfer Planner (Beam Search)
Evaluates squad transition decisions over horizons of $H \in \{5, 10\}$ gameweeks:
- Tracks cumulative free transfers (rolling up to a maximum of 5).
- Penalizes points hits: $\text{Hit Cost} = 4 \times \max(0, \text{Transfers} - \text{Free Transfers})$.
- Prunes suboptimal transfer branches using beam search (width = 6) across Optimal, Patient, and Aggressive profiles.

### 3. Monte Carlo Captaincy Simulation
Generates 10,000 probabilistic match outcomes per candidate:
$$\text{Simulated Score} = \max\left(0, \mathcal{N}\left(\mu = \text{xP}, \sigma = \mu \times 0.45\right)\right) \times \text{Venue Factor} \times \text{Availability Factor}$$
Computes empirical floor (5th percentile), ceiling (95th percentile), return probability ($P(\text{score} \ge 5)$), and haul probability ($P(\text{score} \ge 10)$).

---

## 🔌 API Reference & Example Payloads

The REST backend provides 42 endpoints grouped under domain sub-routers at `/api/v1`:

| Router | Method | Endpoint | Description |
| :--- | :--- | :--- | :--- |
| **General** | `GET` | `/api/v1/health` | Service status and active model verification |
| **General** | `GET` | `/api/v1/players` | Filter players by position, budget, and sort criteria |
| **General** | `GET` | `/api/v1/fixtures/fdr-matrix` | 5-gameweek Fixture Difficulty Rating matrix |
| **Predictions** | `GET` | `/api/v1/predictions/{gw}` | Point predictions for all players in a gameweek |
| **Predictions** | `POST` | `/api/v1/model/production/select` | Switch production model checkpoint |
| **Squad** | `GET` | `/api/v1/manager/{id}/team` | 15-man squad, pitch lineup, health, and projected points |
| **Squad** | `POST` | `/api/v1/manager/{id}/what-if` | Simulate custom lineup adjustments and delta xP |
| **Transfers** | `POST` | `/api/v1/optimize/squad` | Solve mathematical optimal 15-player squad via ILP |
| **Transfers** | `POST` | `/api/v1/transfers/simulate` | Simulate transfers, hits, and re-optimized starting XI |
| **Transfers** | `POST` | `/api/v1/transfers/multi-gw-plan` | Generate multi-gameweek transfer plans |
| **Captaincy** | `GET` | `/api/v1/captains/{gw}` | Monte Carlo captaincy distributions & archetypes |
| **Model Lab** | `POST` | `/api/v1/model/train` | Train or load cached ML experiment on historical gameweeks |
| **Analysis** | `GET` | `/api/v1/analysis/goal-distribution` | Pitch-zone goal distribution analysis |

### Concrete Request & Response Examples

#### 1. Simulate Transfer Combination
`POST /api/v1/transfers/simulate`

```bash
curl -X POST http://localhost:8000/api/v1/transfers/simulate \
  -H "Content-Type: application/json" \
  -d '{
    "gameweek": 11,
    "current_squad": [350, 351, 19, 20, 21, 22, 23, 220, 221, 222, 223, 224, 300, 301, 302],
    "transfers_out": [300],
    "transfers_in": [355],
    "bank": 1.5,
    "free_transfers": 1
  }'
```

```json
{
  "valid": true,
  "num_transfers": 1,
  "free_transfers": 1,
  "transfer_hit_penalty": 0,
  "baseline_points": 58.4,
  "new_projected_points": 61.2,
  "gross_points_gain": 2.8,
  "net_points_gain": 2.8,
  "gain_3gw": 7.4,
  "new_bank": 0.3,
  "new_formation": "3-5-2",
  "captain": {"player_id": 355, "web_name": "Haaland"}
}
```

#### 2. Train or Match Model Experiment
`POST /api/v1/model/train`

```bash
curl -X POST http://localhost:8000/api/v1/model/train \
  -H "Content-Type: application/json" \
  -d '{
    "model_type": "xgboost",
    "min_gw": 1,
    "max_gw": 10,
    "hyperparameters": {
      "n_estimators": 100,
      "max_depth": 5,
      "learning_rate": 0.05
    },
    "force_retrain": false
  }'
```

```json
{
  "status": "success",
  "cached": true,
  "message": "⚡ Loaded existing experiment from intelligent cache (v1.1.0)",
  "metrics": {
    "mae": 1.28,
    "rmse": 1.84,
    "r2": 0.42,
    "spearman_rho": 0.61,
    "top_10_accuracy": 0.70
  }
}
```

---

## 🧪 Testing & Verification

The codebase includes **13 comprehensive test suites with 128 tests** covering all layers:

```bash
# Execute entire test suite using uv
uv run pytest -v

# Execute specific functional domains:
uv run pytest tests/test_transfers.py -v          # Multi-GW planner & simulation
uv run pytest tests/test_caching.py -v            # Tier 1 in-memory client & service caching
uv run pytest tests/test_model_consistency.py -v  # Model provenance & persistence
uv run pytest tests/test_model_lab.py -v          # Training restrictions & config hashing
uv run pytest tests/test_lineup.py -v             # Formation solver & health evaluator
uv run pytest tests/test_api.py -v                # FastAPI REST router integration
```

### Test Coverage Breakdown
- `test_api.py` (14 tests): All REST routes, query filters, status responses.
- `test_transfers.py` (24 tests): Projections, diagnostics, budget bounds, beam search.
- `test_model_lab.py` (16 tests): Completed gameweek validation, config hashing, data caching.
- `test_model_consistency.py` (8 tests): XGBoost/LightGBM model provenance, zero silent fallbacks.
- `test_caching.py` (8 tests): Microsecond memory cache, invalidation hooks, socket probing.
- `test_lineup.py` (9 tests): 7-formation solver, captain selection, what-if delta calculations.
- `test_captaincy.py` (8 tests): Monte Carlo probability bounds, archetype categorization.
- `test_goal_distribution.py` (9 tests): Pitch zone taxonomy, radar rankings.
- `test_features.py` (4 tests): Temporal boundaries, no NaN/inf values.
- `test_data.py` (7 tests): API client, FileCache TTL expiration.
- `test_optimization.py` (5 tests): PuLP linear program constraints, club limits.
- `test_service.py` (7 tests): Facade logic, gameweek detection.
- `test_models.py` (5 tests): Predictor fit/predict cycles, evaluation metrics.

---

## 🐳 Docker Deployment

The project provides complete multi-container Docker Compose orchestration with PostgreSQL 16:

### 1. Build and Run Containers:
```bash
docker compose up -d --build
```

### 2. Services Exposed:
- **FastAPI REST API**: `http://localhost:8000` (Swagger at `http://localhost:8000/docs`)
- **Streamlit Dashboard**: `http://localhost:8501`
- **PostgreSQL Database**: `localhost:5432` (`fpl_analyst` database)

### 3. Check Container Status & Logs:
```bash
docker compose ps
docker compose logs -f api
docker compose logs -f dashboard
```

### 4. Stop Containers:
```bash
docker compose down
```

---

## ⚠️ Known Limitations & Roadmap

### Known Limitations
- **Understat Match Delays**: Understat scraping relies on public HTML table availability; immediate post-match data may lag official FPL telemetry by several hours.
- **Official API Deadlines**: FPL servers intermittently lock team data during active gameweek deadline processing.
- **Rotation Forecasting**: While injury flags and minutes percentages are modeled, unpredictable last-minute manager press conference updates require manual monitoring.

### Future Roadmap
- [ ] **Automated Chip Strategy Optimizer**: Integrated Integer Programming optimization for Free Hit, Wildcard, Bench Boost, and Triple Captain chips.
- [ ] **Expected Minutes Beta Distribution**: Probabilistic substitution modeling based on historical substitute appearances and manager substitution patterns.
- [ ] **Email & Push Deadline Notifications**: Scheduled Discord/Telegram webhooks alerting managers to urgent team injury updates prior to gameweek deadlines.

---

## 📜 License

Distributed under the **MIT License**. See `LICENSE` for details.
