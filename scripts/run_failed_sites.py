# scripts/run_failed_sites.py
import re
import subprocess
import sys
from pathlib import Path

def site_id(p: Path) -> int:
    m = re.search(r"(\d+)", p.stem)
    if not m:
        raise ValueError(f"Cannot parse site id from {p.name}")
    return int(m.group(1))

def main():
    ROOT = Path(__file__).resolve().parents[1]          # 프로젝트 루트
    DATA_DIR = ROOT / "data" / "sites"
    EXP_DIR  = ROOT / "runs" / "exp_20260209"           # 너 exp 폴더명 맞게

    PYTHON = sys.executable                              # 현재 실행 중인 python
    RUN_SITE = ROOT / "scripts" / "run_site.py"

    TARGET = "inflow"
    FEATURES = ["rain"]

    csvs = sorted(DATA_DIR.glob("*.csv"), key=site_id)

    print(f"[INFO] ROOT     : {ROOT}")
    print(f"[INFO] DATA_DIR : {DATA_DIR} (csvs={len(csvs)})")
    print(f"[INFO] EXP_DIR  : {EXP_DIR}")
    print(f"[INFO] PYTHON   : {PYTHON}")

    for csv in csvs:
        sid = site_id(csv)
        site_dir = EXP_DIR / f"site_{sid:03d}"
        site_dir.mkdir(parents=True, exist_ok=True)

        # ✅ “학습 성공” 기준: best 3개가 다 있으면 스킵
        need = [
            site_dir / "best_rnn.json",
            site_dir / "best_lstm.json",
            site_dir / "best_seq2seq.json",
        ]
        if all(p.exists() for p in need):
            print(f"[SKIP] site {sid:03d} already has best jsons")
            continue

        print(f"[RETRY] site {sid:03d} (missing best jsons)")

        cmd = [
            PYTHON, str(RUN_SITE),
            "--csv", str(csv),
            "--save_dir", str(site_dir),
            "--target", TARGET,
            "--features", *FEATURES,
        ]

        # ⭐ 중요: cwd를 ROOT로 고정 (src import 문제 예방)
        r = subprocess.run(cmd, cwd=str(ROOT))
        if r.returncode != 0:
            print(f"[FAIL] site {sid:03d} (returncode={r.returncode})")

    print("[DONE] retry finished.")

if __name__ == "__main__":
    main()
