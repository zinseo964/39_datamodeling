import numpy as np
import pandas as pd
from typing import Tuple, List, Optional

# ------------------------
# Lazy imports (so the script can show helpful errors if not installed)
# ------------------------
def _lazy_imports():
    try:
        import optuna
    except Exception as e:
        raise RuntimeError("Optuna is required. Install with: pip install optuna") from e

    try:
        import tensorflow as tf
        from tensorflow.keras import layers, optimizers, losses, callbacks, models
    except Exception as e:
        raise RuntimeError("TensorFlow is required. Install with: pip install tensorflow") from e

    try:
        from sklearn.preprocessing import StandardScaler, MinMaxScaler
    except Exception as e:
        raise RuntimeError("scikit-learn is required. Install with: pip install scikit-learn") from e

    return optuna, tf, layers, optimizers, losses, callbacks, models, StandardScaler, MinMaxScaler

# ------------------------
# Utilities
# ------------------------
def set_seeds(seed: int):
    import random, numpy as np, tensorflow as tf
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)


def scale_and_window(df: pd.DataFrame,
                     feature_cols: List[str],
                     target_col: str,
                     seq_len: int,
                     horizon: int,
                     scaler_type: str = "standard",
                     datetime_col: Optional[str] = None):
    from sklearn.preprocessing import StandardScaler, MinMaxScaler

    X = df[feature_cols].values.astype(np.float32)
    y = df[target_col].values.astype(np.float32).reshape(-1, 1)

    if scaler_type == "standard":
        x_scaler = StandardScaler()
        y_scaler = StandardScaler()
    elif scaler_type == "minmax":
        x_scaler = MinMaxScaler()
        y_scaler = MinMaxScaler()
    else:
        raise ValueError("SCALER must be 'standard' or 'minmax'")

    Xs = x_scaler.fit_transform(X)
    ys = y_scaler.fit_transform(y)

    # datetime 준비
    if datetime_col is not None:
        dt = pd.to_datetime(df[datetime_col], errors="coerce")
        if dt.isna().all():
            raise ValueError(f"Failed to parse datetime column '{datetime_col}'.")
        dt = dt.to_numpy()  # datetime64 배열

    def make_windows(Xa, ya, seq_len, horizon, dt_arr=None):
        X_list, y_list, d_list = [], [], []
        T = len(Xa)
        for t in range(T - seq_len - horizon + 1):
            X_list.append(Xa[t: t + seq_len])
            y_list.append(ya[t + seq_len-1: t + seq_len + horizon-1, 0])  # (H,)

            if dt_arr is not None:
                # y의 첫 시점(= t+seq_len-1)을 이 샘플의 대표 날짜로 저장
                d_list.append(dt_arr[t + seq_len - 1])

        X_arr = np.asarray(X_list, dtype=np.float32)
        y_arr = np.asarray(y_list, dtype=np.float32)
        if dt_arr is not None:
            d_arr = np.asarray(d_list)
            return X_arr, y_arr, d_arr
        return X_arr, y_arr, None

    Xw, yw, dates_w = make_windows(Xs, ys, seq_len, horizon, dt if datetime_col else None)
    return Xw, yw, dates_w, x_scaler, y_scaler


from pathlib import Path

def load_data(
    csv_path: str,
    target_col: str,
    feature_cols: List[str],
    datetime_col: Optional[str] = None,
    fillna_method: str = "ffill",   # ✅ 기본값 변경 (중요)
) -> Tuple[pd.DataFrame, List[str], str]:
    """
    Load a CSV robustly (notebook-safe: no __file__).

    - Accepts absolute paths or paths relative to the current working directory.
    - Trims column names.
    - Optionally parses/sorts a datetime column.
    - Handles sentinel missing values (-99).
    """

    p = Path(csv_path)
    if not p.is_absolute():
        p = (Path.cwd() / p).resolve()

    if not p.exists():
        raise FileNotFoundError(
            f"CSV file not found.\n  input: {csv_path}\n  resolved: {p}"
        )

    # --- robust CSV read ---
    for kwargs in (
        {"sep": ",", "encoding": "utf-8"},
        {"sep": ",", "encoding": "cp949"},
        {"sep": None, "encoding": "utf-8", "engine": "python"},
        {"sep": None, "encoding": "cp949", "engine": "python"},
    ):
        try:
            df = pd.read_csv(p, **kwargs)
            break
        except Exception:
            pass
    else:
        raise RuntimeError("Failed to read CSV with all tried encodings.")

    # --- clean column names ---
    df.columns = [str(c).strip() for c in df.columns]

    needed = [target_col] + list(feature_cols)
    missing = [c for c in needed if c not in df.columns]
    if datetime_col and datetime_col not in df.columns:
        missing.append(datetime_col)
    if missing:
        raise KeyError(f"Missing required columns: {missing}")

    # =========================================================
    # ✅ 핵심 수정 1: numeric coercion 먼저
    # =========================================================
    for c in needed:
        df[c] = (
            df[c]
            .astype(str)
            .str.replace(",", "", regex=False)
            .str.strip()
        )
        df[c] = pd.to_numeric(df[c], errors="coerce")

    # =========================================================
    # ✅ 핵심 수정 2: sentinel -99 → NaN
    # =========================================================
    df[needed] = df[needed].replace([-99, -99.0], np.nan)

    # =========================================================
    # datetime 처리
    # =========================================================
    if datetime_col:
        df[datetime_col] = pd.to_datetime(df[datetime_col], errors="coerce")
        if df[datetime_col].isna().all():
            raise ValueError(f"Failed to parse datetime column '{datetime_col}'.")
        df = df.sort_values(datetime_col)

    # =========================================================
    # ✅ 핵심 수정 3: 시계열 결측 처리 (권장)
    # =========================================================
    if fillna_method == "ffill":
        df[needed] = df[needed].ffill().bfill()
    elif fillna_method == "bfill":
        df[needed] = df[needed].bfill().ffill()
    elif fillna_method == "zero":
        df[needed] = df[needed].fillna(0)
    elif fillna_method == "none":
        # Optuna/RNN에서는 거의 반드시 NaN 터짐 → 경고
        if df[needed].isna().any().any():
            raise ValueError(
                "NaNs remain in data with fillna_method='none'. "
                "This will break model training."
            )
    else:
        raise ValueError(f"Unsupported fillna_method: {fillna_method}")

    return df, feature_cols, target_col



def time_split(X: np.ndarray, y: np.ndarray, val_ratio: float, test_ratio: float):
    N = len(X)
    n_test = int(N * test_ratio)
    n_val = int(N * val_ratio)
    n_train = N - n_val - n_test
    if n_train <= 0 or n_val <= 0 or n_test <= 0:
        raise ValueError("Invalid split sizes. Adjust VAL_RATIO and TEST_RATIO.")
    X_train, y_train = X[:n_train], y[:n_train]
    X_val, y_val = X[n_train:n_train+n_val], y[n_train:n_train+n_val]
    X_test, y_test = X[n_train+n_val:], y[n_train+n_val:]
    return (X_train, y_train), (X_val, y_val), (X_test, y_test)

def year_split_by_ranges(X, y, dates, train_years, val_years, test_years):
    years = pd.to_datetime(dates).year.values

    train_mask = (years >= train_years[0]) & (years <= train_years[1])
    val_mask   = (years >= val_years[0])   & (years <= val_years[1])
    test_mask  = (years >= test_years[0])  & (years <= test_years[1])

    return (X[train_mask], y[train_mask]), (X[val_mask], y[val_mask]), (X[test_mask], y[test_mask])


# ------------------------
# Model builders
# ------------------------
def build_rnn(input_shape: Tuple[int, int],
              horizon: int,
              hidden_units: int = 128,
              layers_n: int = 1,
              dropout: float = 0.0,
              recurrent_dropout: float = 0.0):
    
    import tensorflow as tf
    layers = tf.keras.layers
    models = tf.keras.models

    inp = layers.Input(shape=input_shape)
    x = inp
    for li in range(layers_n):
        return_sequences = (li < layers_n - 1)
        x = layers.SimpleRNN(hidden_units, return_sequences=return_sequences,
                             dropout=dropout, recurrent_dropout=recurrent_dropout)(x)
    x = layers.Dense(horizon)(x)
    model = models.Model(inp, x, name="SimpleRNN")
    return model


def build_lstm(input_shape: Tuple[int, int],
               horizon: int,
               hidden_units: int = 128,
               layers_n: int = 1,
               dropout: float = 0.0,
               recurrent_dropout: float = 0.0,
               bidirectional: bool = False):
   
    import tensorflow as tf
    layers = tf.keras.layers
    models = tf.keras.models

    inp = layers.Input(shape=input_shape)
    x = inp
    for li in range(layers_n):
        return_sequences = (li < layers_n - 1)
        rnn_layer = layers.LSTM(hidden_units, return_sequences=return_sequences,
                                dropout=dropout, recurrent_dropout=recurrent_dropout)
        if bidirectional:
            x = layers.Bidirectional(rnn_layer)(x)
        else:
            x = rnn_layer(x)
    x = layers.Dense(horizon)(x)
    model = models.Model(inp, x, name="LSTM")
    return model


# --------------------------------------------------------
# Attention blocks
# --------------------------------------------------------
import tensorflow as tf

class BahdanauAttention(tf.keras.layers.Layer):
    def __init__(self, units: int, **kwargs):
        super().__init__(**kwargs)
        self.W1 = tf.keras.layers.Dense(units)
        self.W2 = tf.keras.layers.Dense(units)
        self.V  = tf.keras.layers.Dense(1)

    def call(self, query, values):
        query_with_time_axis = tf.expand_dims(query, 1)
        score = self.V(tf.nn.tanh(self.W1(values) + self.W2(query_with_time_axis)))
        attn = tf.nn.softmax(score, axis=1)
        context = tf.reduce_sum(attn * values, axis=1)
        return context, attn


class LuongAttention(tf.keras.layers.Layer):
    def __init__(self, units: int, **kwargs):
        super().__init__(**kwargs)
        self.W = tf.keras.layers.Dense(units)

    def call(self, query, values):
        q = tf.expand_dims(self.W(query), 1)
        score = tf.matmul(q, values, transpose_b=True)
        attn = tf.nn.softmax(score, axis=-1)
        context = tf.matmul(attn, values)
        context = tf.squeeze(context, axis=1)
        return context, attn


# --------------------------------------------------------
# Seq2Seq Forecaster (encoder–decoder, autoregressive)
# --------------------------------------------------------
class Seq2SeqForecaster(tf.keras.Model):
    """
    Encoder–decoder 기반 다중 스텝 예측 모델.
    - 입력:  (B, T, F)
    - 출력:  (B, H)  (H = horizon)
    - attention: None / "Bahdanau" / "Luong"
    - teacher_forcing_ratio: 인자는 보존하지만, 현재 call() 안에서는 사용하지 않음
      (즉, 완전히 autoregressive 디코딩)
    """
    def __init__(
        self,
        input_dim: int,
        horizon: int,
        hidden: int = 128,
        layers_n: int = 1,
        attention: Optional[str] = None,
        teacher_forcing_ratio: float = 1.0,
        **kwargs,
    ):
        super().__init__(**kwargs)

        self.input_dim = int(input_dim)
        self.horizon   = int(horizon)
        self.hidden    = int(hidden)
        self.layers_n  = int(layers_n)
        self.teacher_forcing_ratio = float(teacher_forcing_ratio)

        # Encoder: LSTM stack
        self.enc_layers = [
            tf.keras.layers.LSTM(
                self.hidden,
                return_sequences=True,
                return_state=True,
                name=f"enc_lstm_{i}",
            )
            for i in range(self.layers_n)
        ]

        # Decoder: LSTMCell stack (step-by-step decoding)
        self.dec_cells = [
            tf.keras.layers.LSTMCell(self.hidden, name=f"dec_cell_{i}")
            for i in range(self.layers_n)
        ]

        # Attention
        if attention == "Bahdanau":
            self.attn = BahdanauAttention(self.hidden, name="bahdanau_attention")
        elif attention == "Luong":
            self.attn = LuongAttention(self.hidden, name="luong_attention")
        else:
            self.attn = None

        # Output projection (scalar 1개)
        self.proj = tf.keras.layers.Dense(1, name="proj_out")

    # -----------------------------
    # Encoder helper
    # -----------------------------
    def _encode(self, x, training=False):
        """
        x: (B, T, F)
        반환:
          enc_out   : (B, T, hidden)
          enc_states: [(h1, c1), (h2, c2), ...]
        """
        enc_out = x
        enc_states = []
        for enc_l in self.enc_layers:
            enc_out, h, c = enc_l(enc_out, training=training)
            enc_states.append((h, c))
        return enc_out, enc_states

    # -----------------------------
    # call: autoregressive decoding
    # -----------------------------
    def call(self, inputs, training=False):
        """
        inputs: (B, T, F)
        returns: (B, horizon)
        """
        x = inputs
        batch_size = tf.shape(x)[0]

        # 1) Encode
        enc_out, enc_states = self._encode(x, training=training)
        current_states = enc_states  # list[(h,c), ...]

        # attention query = last layer h
        query_h = current_states[-1][0]

        # 2) Decoder initial input: zeros (B,1,1)
        dec_input = tf.zeros((batch_size, 1, 1), dtype=x.dtype)
        outputs = []

        for _ in range(self.horizon):
            # Attention context (optional)
            if self.attn is not None:
                context, _ = self.attn(query_h, enc_out)  # context: (B, hidden)
                step_in = tf.concat([tf.squeeze(dec_input, 1), context], axis=-1)  # (B, 1+hidden)
            else:
                step_in = tf.squeeze(dec_input, 1)  # (B, 1)

            # Stacked LSTMCell decoding
            new_states = []
            rnn_output = step_in
            for i, cell in enumerate(self.dec_cells):
                h_i, c_i = current_states[i]
                rnn_output, [h_new, c_new] = cell(
                    rnn_output, states=[h_i, c_i], training=training
                )
                new_states.append((h_new, c_new))

            current_states = new_states
            query_h = current_states[-1][0]

            # Output projection: (B,) scalar
            y_step = self.proj(tf.expand_dims(rnn_output, 1))  # (B,1,1)
            y_scalar = tf.squeeze(y_step, axis=[1, 2])         # (B,)
            outputs.append(y_scalar)

            # Autoregressive input for next step
            dec_input = tf.reshape(y_scalar, (batch_size, 1, 1))

        # (B, horizon)
        y_pred = tf.stack(outputs, axis=1)
        return y_pred

# --------------------------------------------------------
# 빌더 함수: Optuna / retrain 코드에서 사용할 함수
#  - input_shape: (T, F)
#  - horizon    : 출력 horizon
#  - hidden_units / layers / attention / teacher_forcing_ratio
# --------------------------------------------------------
def build_seq2seq(
    input_shape: Tuple[int, int],
    horizon: int,
    hidden_units: int = 128,
    layers: int = 1,
    attention: Optional[str] = None,
    teacher_forcing_ratio: float = 1.0,
):
    import tensorflow as tf   # ✅ 여기서!

    timesteps, feat = input_shape

    model = Seq2SeqForecaster(
        input_dim=feat,
        horizon=horizon,
        hidden=hidden_units,
        layers_n=layers,
        attention=attention,
        teacher_forcing_ratio=teacher_forcing_ratio,
        name="seq2seq_forecaster",
    )

    dummy_x = tf.zeros((1, timesteps, feat), dtype=tf.float32)
    _ = model(dummy_x, training=False)

    return model

# ------------------------
# Training & Evaluation
# ------------------------
def compile_and_fit(model, lr: float, batch_size: int, y_scaler,
                    X_train, y_train, X_val, y_val,
                    loss_name="huber",
                    early_stop_patience: int = 20,
                    max_epochs: int = 200,
                    verbose: int = 0):
    from tensorflow.keras import optimizers, losses, callbacks

    loss_fn = losses.MeanSquaredError() if loss_name.lower()=="mse" else losses.Huber()
    model.compile(optimizer=optimizers.Adam(learning_rate=lr), loss=loss_fn)

    es = callbacks.EarlyStopping(monitor="val_loss",
                                 patience=early_stop_patience,
                                 restore_best_weights=True,
                                 verbose=0)
    history = model.fit(
        X_train, y_train,
        validation_data=(X_val, y_val),
        epochs=max_epochs,
        batch_size=batch_size,
        callbacks=[es],
        verbose=verbose
    )
    return history

def rmse(y_true, y_pred, y_scaler):
    # inverse scale for interpretability
    y_t = y_scaler.inverse_transform(y_true)
    y_p = y_scaler.inverse_transform(y_pred)
    return float(np.sqrt(np.mean((y_t - y_p) ** 2)))

# ------------------------
# Optuna Objectives
# ------------------------
def make_objective(model_type: str,
                   input_shape: Tuple[int, int],
                   horizon: int, 
                   y_scaler,
                   X_train, y_train, X_val, y_val,
                   early_stop_patience: int = 20,
                   max_epochs: int = 200,    
                   loss_name: str="huber"):
    def objective(trial):
        # Common
        lr = trial.suggest_float("learning_rate", 1e-4, 3e-3, log=True)
        batch_size = trial.suggest_categorical("batch_size", [32, 64])

        # Build by type
        if model_type == "rnn":
            hidden_units = trial.suggest_categorical("hidden_units", [32, 64, 128, 256])
            layers_n = trial.suggest_categorical("layers", [1, 2])
            dropout = trial.suggest_float("dropout", 0.0, 0.4)
            recurrent_dropout = trial.suggest_float("recurrent_dropout", 0.0, 0.3)

            model = build_rnn(input_shape, horizon, hidden_units, layers_n, dropout, recurrent_dropout)

        elif model_type == "lstm":
            hidden_units = trial.suggest_categorical("hidden_units", [32, 64, 128, 256])
            layers_n = trial.suggest_categorical("layers", [1, 2])
            dropout = trial.suggest_float("dropout", 0.0, 0.4)
            recurrent_dropout = trial.suggest_float("recurrent_dropout", 0.0, 0.4)
            bidirectional = trial.suggest_categorical("bidirectional", [False, True])

            model = build_lstm(input_shape, horizon, hidden_units, layers_n, dropout, recurrent_dropout, bidirectional)

        elif model_type == "seq2seq":
            hidden_units = trial.suggest_categorical("hidden_units", [64, 128, 256])
            layers_n = trial.suggest_categorical("layers", [1, 2])
            attention = trial.suggest_categorical("attention", [None, "Bahdanau", "Luong"])
            teacher_forcing_ratio = trial.suggest_float("teacher_forcing_ratio", 0.2, 1.0)

            model = build_seq2seq(input_shape, horizon, hidden_units, layers_n, attention, teacher_forcing_ratio)
        else:
            raise ValueError("Unknown model_type")

        # Compile & fit
        history = compile_and_fit(
            model, lr, batch_size, y_scaler,
            X_train, y_train, X_val, y_val,
            loss_name="huber", verbose=0
        )

        # Evaluate on validation
        y_pred = model.predict(X_val, verbose=0)
        score = rmse(y_val, y_pred, y_scaler)
        return score
    return objective

