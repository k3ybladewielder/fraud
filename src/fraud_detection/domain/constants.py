"""Pure domain constants, feature groups, and default configuration values."""

# Core column names
COL_TIMESTAMP = "datahora_transacao"
COL_ESTABLISHMENT_NAME = "nome_estabelecimento"
COL_ESTABLISHMENT_TYPE = "tipo_estabelecimento"
COL_AMOUNT = "valor_transacao"
COL_CUSTOMER = "nome_cliente"
COL_CITY = "cidade"
COL_TARGET_BOOL = "flag_fraude"
COL_DEVICE_TYPE = "device_type"
COL_IS_NEW_DEVICE = "is_new_device"
COL_TEMPERATURE = "temperatura_celsius"
COL_POSTAL_CODE = "codigo_postal"
COL_INTERNAL_SCORE = "score_interno"
COL_SHIFT = "turno"
COL_AMOUNT_CATEGORY = "valor_categoria"
COL_CITY_REGION = "cidade_regiao"

TARGET_COLUMN = "fraude_int"

# Engineered feature groups
NUMERIC_FEATURES: tuple[str, ...] = (
    "valor_transacao",
    "temperatura_celsius",
    "hour_sin",
    "hour_cos",
    "delta_t_min",
    "amount_ratio",
    "tx_sequence_index",
)

BINARY_FEATURES: tuple[str, ...] = (
    "is_new_device",
    "is_hour_23",
    "is_lunch_time",
    "is_new_night_device",
)

CATEGORICAL_FEATURES: tuple[str, ...] = (
    "tipo_estabelecimento",
    "turno",
    "valor_categoria",
    "cidade_regiao",
    "device_type",
)

MODEL_FEATURES: tuple[str, ...] = (
    *NUMERIC_FEATURES,
    *BINARY_FEATURES,
    *CATEGORICAL_FEATURES,
)

PREDICTION_OUTPUT_COLUMNS: tuple[str, ...] = (
    "datahora_transacao",
    "nome_cliente",
    "valor_transacao",
    "flag_fraude",
    "pred_fraud_int",
    "fraud_probability",
)

# Behavioral & EDA parameters
HOURS_IN_DAY = 24.0
PEAK_FRAUD_HOUR = 23
LUNCH_START_HOUR = 12
LUNCH_END_HOUR = 14
NIGHT_SHIFT_LABEL = "noite"

DEFAULT_DELTA_T_MIN = 999999.0
DEFAULT_AMOUNT_RATIO = 1.0
EPSILON = 1e-5

CENSORSHIP_WINDOW_DAYS = 45
STL_WEEKLY_PERIOD = 7
ACF_DEFAULT_LAGS = 48

MICRO_TX_MAX_AMOUNT = 31.0
MACRO_TX_MIN_AMOUNT = 300.0
IMPOSSIBLE_TRAVEL_MAX_MINUTES = 60.0

INTERNAL_SCORE_THRESHOLD = 0.5
REVIEW_PROB_LOW = 0.50
REVIEW_PROB_HIGH = 0.75

DAYS_OF_WEEK_ORDER: tuple[str, ...] = (
    "Monday",
    "Tuesday",
    "Wednesday",
    "Thursday",
    "Friday",
    "Saturday",
    "Sunday",
)

# Default model hyperparameters
DEFAULT_RANDOM_STATE = 42
DEFAULT_N_SPLITS = 6
DEFAULT_ISO_ESTIMATORS = 200
DEFAULT_ISO_CONTAMINATION = 0.04
DEFAULT_CATBOOST_ITERATIONS = 300
DEFAULT_CATBOOST_LEARNING_RATE = 0.05
DEFAULT_CATBOOST_DEPTH = 6

# Default project paths (relative to repository root; overridden by config.yaml)
DEFAULT_CONFIG_PATH = "config.yaml"
DEFAULT_TRAIN_CSV = ".data/transacoes_historico_2025.csv"
DEFAULT_TEST_CSV = ".data/transacoes_jan2026.csv"
DEFAULT_MODELS_DIR = "artefacts/models"
DEFAULT_OUTPUTS_DIR = "artefacts/outputs"
DEFAULT_ARTIFACTS_PATH = "artefacts/models"
DEFAULT_PREDICTIONS_CSV = ".data/transacoes_jan2026_com_predicoes.csv"
DEFAULT_PLOTS_DIR = "plots"
