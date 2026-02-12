# scripts/run_site.py (맨 위쪽에 추가)
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]  # project/ (scripts의 상위)
sys.path.insert(0, str(ROOT))

# scripts/run_site.py
import os, json, argparse
from pathlib import Path

import numpy as np
import pandas as pd


from src.pipeline import (
    _lazy_imports,
    set_seeds,
    load_data,
    scale_and_window,
    year_split_by_ranges,
    make_objective,
    build_rnn,
    build_lstm,
    build_seq2seq,
)

DEFAULTS = {
    "target":    "inflow",
    "features":  ["rain"],
    "datetime":  "date",
    "seq_len":   31,
    "horizon":   1,
    "scaler":    "standard",
    "val_ratio": 0.15,
    "test_ratio":0.15,
    "train_years": (2004,2009),
    "val_years":   (2010, 2012),
    "test_years":  (2013, 2015),
    "trials_rnn":     25,
    "trials_lstm":    25,
    "trials_seq2seq": 25,
    "seed": 42,
}

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--csv", required=True, help="site csv path (e.g., data/sites_csv/5.csv)")
    p.add_argument("--save_dir", required=True, help="output dir for this site (e.g., runs/exp/site_005)")
    p.add_argument("--target", default=DEFAULTS["target"])
    p.add_argument("--features", nargs="+", default=DEFAULTS["features"])
    p.add_argument("--datetime", default=DEFAULTS["datetime"])
    p.add_argument("--seq_len", type=int, default=DEFAULTS["seq_len"])
    p.add_argument("--horizon", type=int, default=DEFAULTS["horizon"])
    p.add_argument("--scaler", choices=["standard","minmax","none"], default=DEFAULTS["scaler"])
    p.add_argument("--trials_rnn", type=int, default=DEFAULTS["trials_rnn"])
    p.add_argument("--trials_lstm", type=int, default=DEFAULTS["trials_lstm"])
    p.add_argument("--trials_seq2seq", type=int, default=DEFAULTS["trials_seq2seq"])
    p.add_argument("--seed", type=int, default=DEFAULTS["seed"])

    args = p.parse_args()

    csv_path = str(Path(args.csv))
    save_dir = str(Path(args.save_dir))
    os.makedirs(save_dir, exist_ok=True)

    # (재시작 편의) 이미 끝난 site면 스킵
    done_flag = Path(save_dir) / "summary_best.csv"
    if done_flag.exists():
        print(f"[SKIP] already done: {save_dir}")
        return

    # 시드
    set_seeds(args.seed)

    # 데이터 로드/전처리
    df, feature_cols, target_col = load_data(
        csv_path, args.target, args.features, args.datetime, fillna_method="ffill"
    )
    X, y, dates, x_scaler, y_scaler = scale_and_window(
        df, feature_cols, target_col, args.seq_len, args.horizon,
        args.scaler, datetime_col=args.datetime
    )

    (X_train, y_train), (X_val, y_val), (X_test, y_test) = year_split_by_ranges(
        X, y, dates,
        train_years=DEFAULTS["train_years"],
        val_years=DEFAULTS["val_years"],
        test_years=DEFAULTS["test_years"],
    )

    input_shape = (X_train.shape[1], X_train.shape[2])

    # 무거운 라이브러리 로드
    optuna, tf, layers, optimizers, losses, callbacks, models, StandardScaler, MinMaxScaler = _lazy_imports()

    # === Optuna 튜닝 3종 ===
    results = []

    study_rnn = optuna.create_study(direction="minimize", study_name="SimpleRNN")
    study_rnn.optimize(make_objective("rnn", input_shape, args.horizon, y_scaler, X_train, y_train, X_val, y_val),
                       n_trials=args.trials_rnn, show_progress_bar=True)
    best_rnn = {"model": "SimpleRNN", **study_rnn.best_trial.params, "val_rmse": study_rnn.best_value}
    results.append(best_rnn)
    (Path(save_dir) / "best_rnn.json").write_text(json.dumps(best_rnn, indent=2, ensure_ascii=False), encoding="utf-8")

    study_lstm = optuna.create_study(direction="minimize", study_name="LSTM")
    study_lstm.optimize(make_objective("lstm", input_shape, args.horizon, y_scaler, X_train, y_train, X_val, y_val),
                        n_trials=args.trials_lstm, show_progress_bar=True)
    best_lstm = {"model": "LSTM", **study_lstm.best_trial.params, "val_rmse": study_lstm.best_value}
    results.append(best_lstm)
    (Path(save_dir) / "best_lstm.json").write_text(json.dumps(best_lstm, indent=2, ensure_ascii=False), encoding="utf-8")

    study_s2s = optuna.create_study(direction="minimize", study_name="Seq2Seq")
    study_s2s.optimize(make_objective("seq2seq", input_shape, args.horizon, y_scaler, X_train, y_train, X_val, y_val),
                       n_trials=args.trials_seq2seq, show_progress_bar=True)
    best_s2s = {"model": "Seq2Seq", **study_s2s.best_trial.params, "val_rmse": study_s2s.best_value}
    results.append(best_s2s)
    (Path(save_dir) / "best_seq2seq.json").write_text(json.dumps(best_s2s, indent=2, ensure_ascii=False), encoding="utf-8")

    df_res = pd.DataFrame(results).sort_values("val_rmse").reset_index(drop=True)
    df_res.to_csv(Path(save_dir) / "summary_best.csv", index=False, encoding="utf-8-sig")
    print(df_res)


if __name__ == "__main__":
    main()
