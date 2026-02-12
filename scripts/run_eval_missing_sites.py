# scripts/run_eval_missing_sites.py
import re
import subprocess
import sys
from pathlib import Path

def site_id_from_csv(p: Path) -> int:
    m = re.search(r"(\d+)", p.stem)
    if not m:
        raise ValueError(f"Cannot parse site id from {p.name}")
    return int(m.group(1))

def main():
    ROOT = Path(__file__).resolve().parents[1]
    PYTHON = sys.executable

    DATA_DIR = ROOT / "data" / "sites"
    EXP_DIR  = ROOT / "runs" / "exp_20260209"
    EVAL_SITE = ROOT / "scripts" / "eval_site.py"

    TARGET = "inflow"
    FEATURES = ["rain"]
    MODELS = ["rnn", "lstm", "seq2seq"]
    SPLIT = "test"

    csvs = sorted(DATA_DIR.glob("*.csv"), key=site_id_from_csv)

    print(f"[INFO] found {len(csvs)} site csvs in {DATA_DIR}")
    print(f"[INFO] exp_dir: {EXP_DIR}")

    for csv in csvs:
        sid = site_id_from_csv(csv)
        site_dir = EXP_DIR / f"site_{sid:03d}"

        if not site_dir.exists():
            print(f"[SKIP] site {sid:03d}: site_dir not found")
            continue

        for model in MODELS:
            best_json = site_dir / f"best_{model}.json"
            if not best_json.exists():
                print(f"[SKIP] site {sid:03d} {model}: no best json")
                continue

            pred_file = site_dir / f"pred_{SPLIT}_{model}.csv"
            metrics_file = site_dir / f"metrics_{SPLIT}_{model}.json"

            if pred_file.exists() and metrics_file.exists():
                print(f"[OK]   site {sid:03d} {model}: eval already done")
                continue

            print(f"[RUN]  site {sid:03d} {model}: eval missing → run eval_site")

            cmd = [
                PYTHON, str(EVAL_SITE),
                "--csv", str(csv),
                "--save_dir", str(site_dir),
                "--model", model,
                "--best_json", str(best_json),
                "--target", TARGET,
                "--features", *FEATURES,
            ]

            # ⭐ cwd ROOT 고정 (src import 문제 방지)
            r = subprocess.run(cmd, cwd=str(ROOT))
            if r.returncode != 0:
                print(f"[FAIL] site {sid:03d} {model}")

    print("[DONE] eval retry finished.")

if __name__ == "__main__":
    main()
