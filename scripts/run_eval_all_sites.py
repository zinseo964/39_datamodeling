# scripts/run_eval_all_sites.py
import subprocess
from pathlib import Path
import sys
import re

def site_id_from_filename(p: Path) -> int:
    # "5.csv" -> 5, "site_005.csv" -> 5 둘 다 대응
    m = re.search(r"(\d+)", p.stem)
    if not m:
        raise ValueError(f"Cannot parse site id from: {p.name}")
    return int(m.group(1))

def run():
    ROOT = Path(__file__).resolve().parents[1]      # project root
    PYTHON = sys.executable                         # 현재 환경의 python
    DATA_DIR = ROOT / "data" / "sites"
    EXP_DIR = ROOT / "runs" / "exp_20260209"        # ✅ 너 exp 폴더명에 맞춰 필요하면 수정

    TARGET = "inflow"
    FEATURES = ["rain"]

    MODELS = ["rnn", "lstm", "seq2seq"]

    # csv 목록 정렬
    csvs = sorted(DATA_DIR.glob("*.csv"), key=site_id_from_filename)

    print(f"[INFO] found {len(csvs)} site csvs in: {DATA_DIR}")
    print(f"[INFO] exp_dir: {EXP_DIR}")

    for csv_path in csvs:
        sid = site_id_from_filename(csv_path)
        site_dir = EXP_DIR / f"site_{sid:03d}"
        site_dir.mkdir(parents=True, exist_ok=True)

        # best json 경로들
        best_json_map = {
            "rnn": site_dir / "best_rnn.json",
            "lstm": site_dir / "best_lstm.json",
            "seq2seq": site_dir / "best_seq2seq.json",
        }

        for model in MODELS:
            best_json = best_json_map[model]
            if not best_json.exists():
                print(f"[SKIP] site {sid:03d} {model}: missing {best_json.name}")
                continue

            cmd = [
                PYTHON, "scripts/eval_site.py",
                "--csv", str(csv_path),
                "--save_dir", str(site_dir),
                "--model", model,
                "--best_json", str(best_json),
                "--target", TARGET,
                "--features", *FEATURES,
            ]

            print("[RUN]", " ".join(cmd))
            r = subprocess.run(cmd)

            if r.returncode != 0:
                print(f"[FAIL] site {sid:03d} {model} (returncode={r.returncode})")
            else:
                print(f"[OK] site {sid:03d} {model}")

    print("[DONE] eval finished for all sites.")

if __name__ == "__main__":
    run()
