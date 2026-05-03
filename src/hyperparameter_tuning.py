import keras_tuner as kt
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
from tensorflow.keras.optimizers import Adam
from src.sequence_builder import create_sequences, split_time_series


# ============================================================
#  Build model for tuning
# ============================================================
def build_model(hp):
    model = Sequential()

    # LSTM units
    units = hp.Int("lstm_units", min_value=32, max_value=128, step=32)
    model.add(LSTM(
        units,
        activation="tanh",
        return_sequences=False,
        dropout=hp.Float("dropout", 0.0, 0.4, step=0.1)
    ))

    # Dense layers
    dense1 = hp.Int("dense1", 16, 64, step=16)
    model.add(Dense(dense1, activation="relu"))

    dense2 = hp.Int("dense2", 8, 32, step=8)
    model.add(Dense(dense2, activation="relu"))

    model.add(Dense(1))

    # Learning rate
    lr = hp.Float("learning_rate", 1e-4, 1e-2, sampling="log")
    model.compile(optimizer=Adam(lr), loss="mse")

    return model


# ============================================================
#  Run tuner
# ============================================================
def tune_hyperparameters(X_train, y_train, X_val, y_val):
    tuner = kt.RandomSearch(
        build_model,
        objective="val_loss",
        max_trials=20,
        executions_per_trial=1,
        directory="tuning_results",
        project_name="ndvi_lstm"
    )

    tuner.search(
        X_train, y_train,
        validation_data=(X_val, y_val),
        epochs=50,
        batch_size=32
    )

    return tuner.get_best_hyperparameters(1)[0]
