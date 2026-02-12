# scripts/run_all_sites.py
import os, re, subprocess, argparse
from pathlib import Path

def site_id_from_filename(p: Path) -> int:
    # "5.csv" -> 5, "site_005.csv" -> 5 둘 다 대응
    m = re.search(r"(\d+)", p.stem)
    if not m:
        raise ValueError(f"Cannot parse site id from: {p.name}")
    return int(m.group(1))

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", required=True, help="folder containing site csv files")
    ap.add_argument("--exp_dir", required=True, help="runs/exp_xxx folder")
    ap.add_argument("--python", default="python", help="python executable")
    ap.add_argument("--max_sites", type=int, default=None, help="(debug) limit number of sites")
    args = ap.parse_args()

    data_dir = Path(args.data_dir)
    exp_dir = Path(args.exp_dir)
    exp_dir.mkdir(parents=True, exist_ok=True)

    csvs = sorted(data_dir.glob("*.csv"), key=lambda p: site_id_from_filename(p))
    if args.max_sites:
        csvs = csvs[:args.max_sites]

    for csv_path in csvs:
        sid = site_id_from_filename(csv_path)
        out_dir = exp_dir / f"site_{sid:03d}"
        out_dir.mkdir(parents=True, exist_ok=True)

        cmd = [
            args.python, "scripts/run_site.py",
            "--csv", str(csv_path),
            "--save_dir", str(out_dir),
        ]

        print("[RUN]", " ".join(cmd))
        r = subprocess.run(cmd)
        if r.returncode != 0:
            print(f"[FAIL] site {sid} (returncode={r.returncode})")
            # 실패해도 다음 site로 계속 가고 싶으면 continue
            # 즉시 중단하고 싶으면 break
            continue

    print("[DONE] all sites processed.")

if __name__ == "__main__":
    main()
