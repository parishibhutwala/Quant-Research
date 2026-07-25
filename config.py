"""
All settings for the project live here. If you ever want to change
a threshold or a default value, change it here - not inside an agent file.

MVP NOTE: per Phase 1 plan, only a few of these
values are actually used right now (static tickers, single Sharpe
threshold). The rest are defined already so Phase 2 just means
using them, not adding new config.
"""

LLM_PROVIDER = "openrouter"

DEFAULT_TICKERS = ["DDOG", "SNOW", "NET", "MDB", "TEAM"]

LOOKBACK_YEARS = 5

VOLATILITY_PERCENTILE_THRESHOLD = 40

INITIAL_CAPITAL = 100_000
TRANSACTION_COST = 0.001

WALK_FORWARD_SPLITS = 4

MIN_WALK_FORWARD_SHARPE = 0.7
MAX_SHARPE_DEGRADATION_PCT = 50

MAX_ACCEPTANCE_DRAWDOWN = 25
MAX_ASSET_CORRELATION = 0.85         
MAX_SINGLE_ASSET_WEIGHT_PCT = 40     
MAX_ANNUAL_TURNOVER = 6             
MIN_BACKTEST_TRADE_COUNT = 30

MAX_IMPROVEMENT_RETRIES = 3

RAW_DATA_DIR = "data/raw"
PAPERS_DIR = "data/papers"
VECTOR_DB_DIR = "data/vector_db"
SESSIONS_DIR = "data/sessions"
REPORTS_DIR = "outputs/reports"