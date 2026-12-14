"""Run the existing Qwen3 runner in restartable, atomically committed batches."""
import csv
import hashlib
import json
import os
import signal
import subprocess
import sys
import tempfile
from collections import Counter
from pathlib import Path

from prepare import OUT, ROOT, read, write

RUNNER = ROOT / "hpc_vlm_10k/vlm_qwen3_local.py"
PROMPT = ROOT / "prompts/vp_pairwise_definition_v8.txt"
MODEL = "Qwen/Qwen3-VL-8B-Instruct"
BATCH_PAIRS = 2500
FIELDS = ["comparison_id", "image_a", "image_b", "winner", "status",
          "calibrated_score_a", "calibrated_score_b", "calibrated_margin"]
ARGS = [
    "--model", MODEL, "--prompt-file", str(PROMPT),
    "--prompt-version", "vp-definition-score-v8",
    "--score-direction", "lower_is_cleaner", "--max-pixels", "401408",
    "--mec-samples", "3", "--mec-batch-size", "1", "--pair-batch-size", "50",
    "--temperature", "1.0", "--max-new-tokens", "192", "--gpu-only",
    "--progress-every", "50", "--seed", "42",
]
stop = False

def stop_after_batch(_signal, _frame):
    global stop
    stop = True
    print("Slurm warning received. Saving any batch that finishes before the time limit.",
          flush=True)

def checksum(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def pair_key(row):
    return row["image_a"], row["image_b"]

def verify(rows, expected):
    by_pair = {pair_key(r): r for r in rows}
    if len(by_pair) != len(rows) or set(by_pair) != set(expected):
        raise ValueError("Batch audit does not match the expected pair set")
    for r in rows:
        if not r["status"] or (r["status"] == "calibrated"
                                and r["winner"] not in pair_key(r)):
            raise ValueError("Invalid calibrated result")
    return by_pair

def atomic_csv(path, rows):
    temp = path.with_suffix(".tmp")
    write(temp, FIELDS, rows)
    with temp.open("rb") as f:
        os.fsync(f.fileno())
    temp.replace(path)

def run():
    signal.signal(signal.SIGUSR1, stop_after_batch)
    manifest = read(OUT / "pairs.csv")
    if len(manifest) != 162500 or len(read(OUT / "sample.csv")) != 25000:
        raise ValueError("Unexpected cohort size")
    ck = OUT / "checkpoints"
    ck.mkdir(exist_ok=True)
    config = dict(args=ARGS, batch_pairs=BATCH_PAIRS, pairs=checksum(OUT / "pairs.csv"),
                  sample=checksum(OUT / "sample.csv"), prompt=checksum(PROMPT),
                  runner=checksum(RUNNER), base=checksum(ROOT / "vlm_pairwise.py"))
    signature = ck / "config.json"
    if signature.exists():
        if json.loads(signature.read_text()) != config:
            raise ValueError("Resume inputs or settings changed")
    else:
        if any(ck.glob("*.csv")):
            raise ValueError("Checkpoint configuration missing")
        temp = signature.with_suffix(".tmp")
        temp.write_text(json.dumps(config, indent=2))
        temp.replace(signature)
    combined = []
    for start in range(0, len(manifest), BATCH_PAIRS):
        chunk = manifest[start:start+BATCH_PAIRS]
        expected = [pair_key(r) for r in chunk]
        dest = ck / f"{start//BATCH_PAIRS+1:03d}.csv"
        if dest.is_file():
            saved = verify(read(dest), expected)
        else:
            if stop:
                return 75
            with tempfile.TemporaryDirectory(prefix="guvp25-", dir=os.environ.get("SLURM_TMPDIR")) as tmp:
                area = Path(tmp)
                pairs = area / "pairs.csv"
                write(pairs, ["image_a", "image_b"], chunk)
                audit = area / "audit.csv"
                subprocess.run(
                    [sys.executable, str(RUNNER), "--images-dir", str(OUT / "images"),
                     "--pairs", str(pairs), "--limit-pairs", str(len(chunk)),
                     "--output", str(area / "votes.csv"), "--audit-output", str(audit),
                     "--timing-output", str(area / "timing.json"),
                     "--progress-file", str(area / "progress.log"), *ARGS],
                    check=True,
                )
                fresh = verify(read(audit), expected)
                rows = []
                for i, pair in enumerate(expected, start+1):
                    row = {field: fresh[pair][field] for field in FIELDS}
                    row["comparison_id"] = f"comparison-{i:06d}"
                    rows.append(row)
                atomic_csv(dest, rows)
                saved = verify(rows, expected)
        combined.extend(saved[p] for p in expected)
        print(f"Verified checkpoint {dest.stem}: {len(combined)}/{len(manifest)} pairs", flush=True)

    atomic_csv(OUT / "pair_results.csv", combined)
    votes = [r for r in combined if r["status"] == "calibrated" and r["winner"]]
    atomic_csv(OUT / "calibrated_votes.csv", votes)
    print(f"Calibrated votes: {len(votes)}. Status counts: {Counter(r['status'] for r in combined)}", flush=True)
    adj = {}
    for row in votes:
        a, b = pair_key(row)
        adj.setdefault(a, set()).add(b)
        adj.setdefault(b, set()).add(a)
    if len(adj) != 25000:
        raise ValueError("Valid votes do not cover the full cohort")
    stack = [next(iter(adj))]
    seen = set(stack)
    while stack:
        neighbors = adj[stack.pop()] - seen
        stack.extend(neighbors)
        seen.update(neighbors)
    if len(seen) != len(adj):
        raise ValueError("Valid comparison graph is disconnected")
    subprocess.run([sys.executable, str(ROOT / "main.py"),
                    "--input", str(OUT / "calibrated_votes.csv"), "--output-dir", str(OUT),
                    "--dimension", "visual_pollution_v8"], check=True)
    return 0

if __name__ == "__main__":
    raise SystemExit(run())
