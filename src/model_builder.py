from tensorflow.keras import Sequential
from tensorflow.keras.layers import (
    LSTM,
    GRU,
    Bidirectional,
    Conv1D,
    Dense,
    Dropout,
    GlobalAveragePooling1D,
    Input,
    LayerNormalization,
    MaxPooling1D,
)
from tensorflow.keras.metrics import MeanAbsoluteError, RootMeanSquaredError
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.regularizers import l2


DEFAULT_LEARNING_RATE = 1e-3
DEFAULT_DROPOUT = 0.2
DEFAULT_L2 = 1e-4


def _compile(model, learning_rate=DEFAULT_LEARNING_RATE):
    model.compile(
        optimizer=Adam(learning_rate=learning_rate),
        loss="mse",
        metrics=[MeanAbsoluteError(name="mae"), RootMeanSquaredError(name="rmse")],
    )
    return model


def build_lstm(
    input_shape,
    units=64,
    dense_units=(32, 16),
    dropout_rate=DEFAULT_DROPOUT,
    learning_rate=DEFAULT_LEARNING_RATE,
    l2_strength=DEFAULT_L2,
):
    """Single-stack LSTM baseline with regularization for stable comparisons."""
    model = Sequential(
        [
            Input(shape=input_shape),
            LSTM(
                units,
                activation="tanh",
                dropout=dropout_rate,
                kernel_regularizer=l2(l2_strength),
            ),
            Dense(dense_units[0], activation="relu", kernel_regularizer=l2(l2_strength)),
            Dropout(dropout_rate),
            Dense(dense_units[1], activation="relu", kernel_regularizer=l2(l2_strength)),
            Dense(1),
        ],
        name="lstm_regressor",
    )
    return _compile(model, learning_rate)


def build_gru(
    input_shape,
    units=64,
    dense_units=(32, 16),
    dropout_rate=DEFAULT_DROPOUT,
    learning_rate=DEFAULT_LEARNING_RATE,
    l2_strength=DEFAULT_L2,
):
    """GRU baseline with the same head as the LSTM for fair comparison."""
    model = Sequential(
        [
            Input(shape=input_shape),
            GRU(
                units,
                activation="tanh",
                dropout=dropout_rate,
                kernel_regularizer=l2(l2_strength),
            ),
            Dense(dense_units[0], activation="relu", kernel_regularizer=l2(l2_strength)),
            Dropout(dropout_rate),
            Dense(dense_units[1], activation="relu", kernel_regularizer=l2(l2_strength)),
            Dense(1),
        ],
        name="gru_regressor",
    )
    return _compile(model, learning_rate)


def build_bilstm(
    input_shape,
    units=48,
    dense_units=(32, 16),
    dropout_rate=DEFAULT_DROPOUT,
    learning_rate=DEFAULT_LEARNING_RATE,
    l2_strength=DEFAULT_L2,
):
    """
    Bidirectional LSTM with slightly fewer units to control parameter growth.
    Useful as a higher-capacity comparison model.
    """
    model = Sequential(
        [
            Input(shape=input_shape),
            Bidirectional(
                LSTM(
                    units,
                    activation="tanh",
                    dropout=dropout_rate,
                    kernel_regularizer=l2(l2_strength),
                )
            ),
            Dense(dense_units[0], activation="relu", kernel_regularizer=l2(l2_strength)),
            Dropout(dropout_rate),
            Dense(dense_units[1], activation="relu", kernel_regularizer=l2(l2_strength)),
            Dense(1),
        ],
        name="bilstm_regressor",
    )
    return _compile(model, learning_rate)


def build_cnn_lstm(
    input_shape,
    conv_filters=(64, 32),
    lstm_units=48,
    dense_units=(32,),
    dropout_rate=DEFAULT_DROPOUT,
    learning_rate=DEFAULT_LEARNING_RATE,
    l2_strength=DEFAULT_L2,
):
    """
    Hybrid CNN-LSTM model:
    temporal convolutions extract short-range patterns before the LSTM models sequence state.
    """
    model = Sequential(
        [
            Input(shape=input_shape),
            Conv1D(
                filters=conv_filters[0],
                kernel_size=3,
                padding="causal",
                activation="relu",
                kernel_regularizer=l2(l2_strength),
            ),
            LayerNormalization(),
            Dropout(dropout_rate),
            Conv1D(
                filters=conv_filters[1],
                kernel_size=3,
                padding="causal",
                activation="relu",
                kernel_regularizer=l2(l2_strength),
            ),
            MaxPooling1D(pool_size=2),
            LSTM(
                lstm_units,
                activation="tanh",
                dropout=dropout_rate,
                kernel_regularizer=l2(l2_strength),
            ),
            Dense(dense_units[0], activation="relu", kernel_regularizer=l2(l2_strength)),
            Dense(1),
        ],
        name="cnn_lstm_regressor",
    )
    return _compile(model, learning_rate)


def build_cnn(
    input_shape,
    conv_filters=(64, 32),
    dense_units=(64, 32),
    dropout_rate=DEFAULT_DROPOUT,
    learning_rate=DEFAULT_LEARNING_RATE,
    l2_strength=DEFAULT_L2,
):
    """Pure temporal CNN baseline for comparison against recurrent models."""
    model = Sequential(
        [
            Input(shape=input_shape),
            Conv1D(
                filters=conv_filters[0],
                kernel_size=3,
                padding="causal",
                activation="relu",
                kernel_regularizer=l2(l2_strength),
            ),
            LayerNormalization(),
            Dropout(dropout_rate),
            Conv1D(
                filters=conv_filters[1],
                kernel_size=3,
                padding="causal",
                activation="relu",
                kernel_regularizer=l2(l2_strength),
            ),
            GlobalAveragePooling1D(),
            Dense(dense_units[0], activation="relu", kernel_regularizer=l2(l2_strength)),
            Dropout(dropout_rate),
            Dense(dense_units[1], activation="relu", kernel_regularizer=l2(l2_strength)),
            Dense(1),
        ],
        name="cnn_regressor",
    )
    return _compile(model, learning_rate)


MODEL_BUILDERS = {
    "lstm": build_lstm,
    "gru": build_gru,
    "bilstm": build_bilstm,
    "cnn_lstm": build_cnn_lstm,
    "cnn": build_cnn,
}


def build_model_by_name(model_name, input_shape, **kwargs):
    """Factory wrapper for reproducible multi-model experiments."""
    if model_name not in MODEL_BUILDERS:
        valid_names = ", ".join(sorted(MODEL_BUILDERS))
        raise ValueError(f"Unknown model '{model_name}'. Expected one of: {valid_names}")
    return MODEL_BUILDERS[model_name](input_shape, **kwargs)
