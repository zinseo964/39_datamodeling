# scripts/report_all_sites.py
import argparse, re, json
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages

# -------------------------
# metrics
# -------------------------
def rmse(y_true, y_pred):
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))

def mae(y_true, y_pred):
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    return float(np.mean(np.abs(y_true - y_pred)))

def r2_corr(y_true, y_pred):
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    r = np.corrcoef(y_true, y_pred)[0, 1]
    return float(r ** 2)

def nse(y_true, y_pred):
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    return 1 - np.sum((y_true - y_pred)**2) / np.sum((y_true - np.mean(y_true))**2)

def pbias(y_true, y_pred):
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    denom = np.sum(y_true)
    return float(100.0 * np.sum(y_pred - y_true) / denom) if denom != 0 else float("nan")

# -------------------------
# helpers
# -------------------------
def site_id_from_folder(p: Path) -> int:
    # site_006 -> 6
    m = re.search(r"(\d+)", p.name)
    if not m:
        raise ValueError(f"Cannot parse site id from folder: {p}")
    return int(m.group(1))

def load_pred_csv(path: Path) -> pd.DataFrame:
    """
    pred csv 컬럼 가정:
      - date 또는 datetime 또는 index 같은 시간 컬럼이 있으면 사용
      - y_true / y_pred 컬럼이 있어야 함
    만약 네 파일이 컬럼명이 다르면 여기만 바꾸면 됨.
    """
    df = pd.read_csv(path)

    # 표준 컬럼명 자동 추정
    cols = {c.lower(): c for c in df.columns}
    true_col = cols.get("y_true") or cols.get("true") or cols.get("obs") or cols.get("observed")
    pred_col = cols.get("y_pred") or cols.get("pred") or cols.get("prediction") or cols.get("sim")

    if true_col is None or pred_col is None:
        raise KeyError(f"Missing y_true/y_pred in {path.name}. columns={list(df.columns)}")

    # date 컬럼 있으면 파싱
    date_col = None
    for key in ["date", "datetime", "time"]:
        if key in cols:
            date_col = cols[key]
            break

    if date_col is not None:
        df[date_col] = pd.to_datetime(df[date_col], errors="coerce")
        df = df.sort_values(date_col)
        df = df.set_index(date_col)

    out = pd.DataFrame({
        "y_true": pd.to_numeric(df[true_col], errors="coerce"),
        "y_pred": pd.to_numeric(df[pred_col], errors="coerce"),
    }, index=df.index if df.index.name is not None else None)

    out = out.dropna()
    return out

def compute_metrics(df: pd.DataFrame) -> dict:
    yt = df["y_true"].values
    yp = df["y_pred"].values
    return {
        "RMSE": rmse(yt, yp),
        "MAE": mae(yt, yp),
        "R2": r2_corr(yt, yp),
        "NSE": nse(yt, yp),
        "PBIAS(%)": pbias(yt, yp),
        "N": int(len(df)),
    }

# -------------------------
# main
# -------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp_dir", required=True, help="runs/exp_xxx (contains site_### folders)")
    ap.add_argument("--out_dir", default=None, help="output folder (default: exp_dir/report)")
    ap.add_argument("--split", default="test", choices=["train", "val", "test"], help="which split preds to plot/eval")
    ap.add_argument("--select_best_by", default="RMSE", choices=["RMSE", "NSE"], help="best model criterion")
    ap.add_argument("--max_sites", type=int, default=None, help="debug limit")
    args = ap.parse_args()

    exp_dir = Path(args.exp_dir)
    out_dir = Path(args.out_dir) if args.out_dir else (exp_dir / "report")
    out_dir.mkdir(parents=True, exist_ok=True)

    # 네 파일명 규칙이 다르면 여기만 바꿔줘
    # 예: pred_test_rnn.csv / pred_test_lstm.csv / pred_test_seq2seq.csv
    def pred_path(site_dir: Path, model: str) -> Path:
        return site_dir / f"pred_{args.split}_{model}.csv"

    site_dirs = sorted([p for p in exp_dir.iterdir() if p.is_dir() and p.name.startswith("site_")],
                       key=site_id_from_folder)
    if args.max_sites:
        site_dirs = site_dirs[:args.max_sites]

    models = ["rnn", "lstm", "seq2seq"]

    rows = []
    best_choice = []  # for per-site best model

    # (3) 전 지역 best plot을 한꺼번에: 멀티페이지 PDF 추천
    best_pdf = out_dir / f"all_sites_best_{args.split}.pdf"
    pdf = PdfPages(best_pdf)

    for sdir in site_dirs:
        sid = site_id_from_folder(sdir)

        # --------- load predictions & compute metrics ---------
        preds = {}
        mets = {}
        ok_models = []
        for m in models:
            p = pred_path(sdir, m)
            if not p.exists():
                continue
            try:
                dfp = load_pred_csv(p)
                preds[m] = dfp
                mets[m] = compute_metrics(dfp)
                ok_models.append(m)
            except Exception as e:
                print(f"[WARN] site {sid} {m} failed to load: {e}")

        if not ok_models:
            print(f"[SKIP] site {sid}: no pred files for split={args.split}")
            continue

        # --------- site별 metrics row 저장 ---------
        for m in ok_models:
            r = {"site": sid, "model": m, "split": args.split, **mets[m]}
            rows.append(r)

        # --------- (1) site별 3모델 한 그래프 ---------
        fig = plt.figure()
        # true는 한 번만
        any_m = ok_models[0]
        df0 = preds[any_m]
        x = df0.index if df0.index is not None else np.arange(len(df0))
        plt.plot(x, df0["y_true"].values, label="observed")

        for m in ok_models:
            dfm = preds[m]
            x = dfm.index if dfm.index is not None else np.arange(len(dfm))
            plt.plot(x, dfm["y_pred"].values, label=m)

        title = f"site {sid:03d} | {args.split}"
        plt.title(title)
        plt.xlabel("time")
        plt.ylabel("value")
        plt.legend()
        fig.tight_layout()

        fig_path = out_dir / f"site_{sid:03d}_{args.split}_compare_models.png"
        fig.savefig(fig_path, dpi=200)
        plt.close(fig)

        # --------- (2) site별 best 모델 선택 ---------
        if args.select_best_by == "RMSE":
            best_m = min(ok_models, key=lambda m: mets[m]["RMSE"])
        else:  # NSE
            best_m = max(ok_models, key=lambda m: mets[m]["NSE"])

        best_choice.append({
            "site": sid,
            "best_model": best_m,
            "criterion": args.select_best_by,
            "best_value": mets[best_m][args.select_best_by] if args.select_best_by in mets[best_m] else mets[best_m]["RMSE"],
            **{f"{k}_{best_m}": v for k, v in mets[best_m].items()}
        })

        # --------- (3) 전 지역 best 예측 그래프를 PDF에 한 페이지씩 추가 ---------
        dfb = preds[best_m]
        x = dfb.index if dfb.index is not None else np.arange(len(dfb))

        fig2 = plt.figure()
        plt.plot(x, dfb["y_true"].values, label="observed")
        plt.plot(x, dfb["y_pred"].values, label=f"best={best_m}")
        plt.title(f"site {sid:03d} | best={best_m} | {args.split} | {args.select_best_by}={mets[best_m][args.select_best_by] if args.select_best_by in mets[best_m] else mets[best_m]['RMSE']:.4f}")
        plt.xlabel("time")
        plt.ylabel("value")
        plt.legend()
        fig2.tight_layout()
        pdf.savefig(fig2)
        plt.close(fig2)

    pdf.close()

    # --------- (2) 지역별 metrics 요약표 저장 ---------
    if rows:
        df_metrics = pd.DataFrame(rows).sort_values(["site", "model"])
        df_metrics.to_csv(out_dir / f"summary_metrics_{args.split}.csv", index=False)

    if best_choice:
        df_best = pd.DataFrame(best_choice).sort_values("site")
        df_best.to_csv(out_dir / f"summary_best_model_{args.split}.csv", index=False)

    print("[DONE]")
    print(" - per-site compare plots:", out_dir)
    print(" - metrics summary:", out_dir / f"summary_metrics_{args.split}.csv")
    print(" - best per-site summary:", out_dir / f"summary_best_model_{args.split}.csv")
    print(" - all-sites best plots (PDF):", best_pdf)

if __name__ == "__main__":
    main()
