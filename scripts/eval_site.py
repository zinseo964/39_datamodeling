# scripts/eval_site.py
import argparse, json
from pathlib import Path
import numpy as np
import pandas as pd
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]  # .../39_datamodeling
sys.path.insert(0, str(ROOT))

from src.pipeline import (
    _lazy_imports,
    load_data,
    scale_and_window,
    time_split,
    build_rnn,
    build_lstm,
    build_seq2seq,
    compile_and_fit,
)

from src.metrics import rmse, mae, r2, nse, pbias

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True)
    ap.add_argument("--save_dir", required=True)
    ap.add_argument("--model", required=True, choices=["rnn","lstm","seq2seq"])
    ap.add_argument("--best_json", required=True)

    # 데이터/윈도우 설정 (네가 쓰는 기본값과 맞춰야 함)
    ap.add_argument("--target", required=True)
    ap.add_argument("--features", required=True, nargs="+")
    ap.add_argument("--seq_len", type=int, default=31)
    ap.add_argument("--horizon", type=int, default=1)
    ap.add_argument("--val_ratio", type=float, default=0.15)
    ap.add_argument("--test_ratio", type=float, default=0.15)
    ap.add_argument("--fillna", default="ffill", choices=["none","ffill","bfill","zero"])
    ap.add_argument("--scaler", default="standard", choices=["standard","minmax"])
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--max_epochs", type=int, default=200)
    ap.add_argument("--patience", type=int, default=20)
    args = ap.parse_args()

    save_dir = Path(args.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    # ensure deps
    optuna, tf, layers, optimizers, losses, callbacks, models, StandardScaler, MinMaxScaler = _lazy_imports()

    # 1) best params load
    best = json.loads(Path(args.best_json).read_text(encoding="utf-8"))
    # best json 형태가 {"model":..., "val_rmse":..., 나머지 params...}일 수 있어서
    # model/val_rmse 같은 키 제거
    best_params = dict(best)
    for k in ["model", "val_rmse", "best_value", "trial_number"]:
        best_params.pop(k, None)

    # 2) load -> window
    df, feature_cols, target_col = load_data(
        args.csv, args.target, args.features, datetime_col=None, fillna_method=args.fillna
    )
    X, y, dates, x_scaler, y_scaler = scale_and_window(
        df, args.features, args.target,
        seq_len=args.seq_len, horizon=args.horizon,
        scaler_type=args.scaler, datetime_col=None
    )

    (X_train, y_train), (X_val, y_val), (X_test, y_test) = time_split(X, y, args.val_ratio, args.test_ratio)
    input_shape = (X_train.shape[1], X_train.shape[2])

    # 3) build model with best params
    if args.model == "rnn":
        model = build_rnn(
            input_shape=input_shape,
            horizon=args.horizon,
            hidden_units=best_params["hidden_units"],
            layers_n=best_params["layers"],
            dropout=best_params.get("dropout", 0.0),
            recurrent_dropout=best_params.get("recurrent_dropout", 0.0),
        )
        lr = best_params["learning_rate"]
        bs = best_params["batch_size"]

    elif args.model == "lstm":
        model = build_lstm(
            input_shape=input_shape,
            horizon=args.horizon,
            hidden_units=best_params["hidden_units"],
            layers_n=best_params["layers"],
            dropout=best_params.get("dropout", 0.0),
            recurrent_dropout=best_params.get("recurrent_dropout", 0.0),
            bidirectional=best_params.get("bidirectional", False),
        )
        lr = best_params["learning_rate"]
        bs = best_params["batch_size"]

    else:  # seq2seq
        model = build_seq2seq(
            input_shape=input_shape,
            horizon=args.horizon,
            hidden_units=best_params["hidden_units"],
            layers=best_params["layers"],
            attention=best_params.get("attention", None),
            teacher_forcing_ratio=best_params.get("teacher_forcing_ratio", 1.0),
        )
        lr = best_params["learning_rate"]
        bs = best_params["batch_size"]

    # 4) retrain (train+val로 합쳐 학습하는 방식)
    X_tv = np.concatenate([X_train, X_val], axis=0)
    y_tv = np.concatenate([y_train, y_val], axis=0)

    compile_and_fit(
        model, lr=lr, batch_size=bs, y_scaler=y_scaler,
        X_train=X_tv, y_train=y_tv, X_val=X_val, y_val=y_val,
        loss_name="huber",
        early_stop_patience=args.patience,
        max_epochs=args.max_epochs,
        verbose=0
    )

    # 5) predict (val/test)
    y_pred_val = model.predict(X_val, verbose=0)
    y_pred_test = model.predict(X_test, verbose=0)

    # inverse scale
    y_true_val = y_scaler.inverse_transform(y_val)
    y_true_test = y_scaler.inverse_transform(y_test)
    y_pred_val_i = y_scaler.inverse_transform(y_pred_val)
    y_pred_test_i = y_scaler.inverse_transform(y_pred_test)

    # 6) metrics (test 기준 저장)
    metrics = {
        "RMSE": rmse(y_true_test, y_pred_test_i),
        "MAE": mae(y_true_test, y_pred_test_i),
        "R2": r2(y_true_test, y_pred_test_i),
        "NSE": nse(y_true_test, y_pred_test_i),
        "PBIAS(%)": pbias(y_true_test, y_pred_test_i),
        "N_test": int(len(y_true_test)),
    }
    (save_dir / f"metrics_test_{args.model}.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    # 7) save pred csv
    pd.DataFrame({"y_true": y_true_test.reshape(-1), "y_pred": y_pred_test_i.reshape(-1)}).to_csv(
        save_dir / f"pred_test_{args.model}.csv", index=False
    )

    # 8) save model
    model.save(save_dir / f"best_model_{args.model}.keras")

    print("[OK]", args.model, "saved to", save_dir)

if __name__ == "__main__":
    main()
