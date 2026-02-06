from keras.models import Sequential
from keras.layers import LSTM, Dense
from keras.callbacks import EarlyStopping

def train_lstm_model(X, y):
    model = Sequential()
    model.add(LSTM(64, input_shape=(X.shape[1], X.shape[2])))
    model.add(Dense(1))

    model.compile(optimizer="adam", loss="mean_squared_error")

    early_stop = EarlyStopping(
        monitor="loss",
        patience=2,
        restore_best_weights=True
    )

    model.fit(
        X,
        y,
        epochs=20,
        batch_size=32,
        callbacks=[early_stop],
        verbose=0
    )

    return model



def predict_next_price(model, last_sequence, scaler):
    last_sequence = last_sequence.reshape(
        (1, last_sequence.shape[0], last_sequence.shape[1])
    )

    prediction = model.predict(last_sequence, verbose=0)

   
    close_price = scaler.inverse_transform(
        [[prediction[0][0]] + [0] * (scaler.n_features_in_ - 1)]
    )[0][0]

    return close_price
