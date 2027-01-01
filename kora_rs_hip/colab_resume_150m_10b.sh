#!/usr/bin/env bash
# Turnkey Colab G4 (RTX PRO 6000 Blackwell 96 GiB, sm_120) continuation script
# for Kora-150M v5.0 Lean-A Ouro Adaptive @ 4K (10.0B WSD horizon).
#
# Seamlessly resumes the Modal Phase 1 checkpoint (step 16,774 = 3.30B tokens,
# trained on B200 B=48x4096xA=1 + H200 B=24x4096xA=2 = 196,608 tok/step)
# on Colab G4 using B=24 x T=4096 x A=2 (identical 196,608 tok/step, ~79 GiB VRAM)
# through step 50,862 (10.00B + 15% WSD cosine decay).
#
# Prerequisites on Colab G4:
#   1. Pull checkpoint + corpus from Modal Volumes (readable even after compute cap):
#        pip install -q modal
#        modal token set --token-id ... --token-secret ...
#        mkdir -p /content/run/kora150m_v50_4k_10b/checkpoints /content/data
#        modal volume get kora-v50-out kora150m_v50_4k_10b/checkpoints/LATEST \
#            /content/run/kora150m_v50_4k_10b/checkpoints/
#        modal volume get kora-v50-out kora150m_v50_4k_10b/checkpoints/step_000016774 \
#            /content/run/kora150m_v50_4k_10b/checkpoints/step_000016774
#        modal volume get kora-v50-out kora150m_v50_4k_10b/metrics.jsonl \
#            /content/run/kora150m_v50_4k_10b/
#        modal volume get kora-v50-data corpus_v2_32k /content/data/corpus_v2_32k
#        modal volume get kora-v50-data val_510m /content/data/val_510m
#   2. Optional: set SYNC_DRIVE_DIR=/content/drive/MyDrive/kora150m_v50_4k_10b
#      to mirror every committed SHA-256 checkpoint generation to Google Drive.
#   3. Run this script:
#        bash kora_rs_hip/colab_resume_150m_10b.sh

set -euo pipefail
export LC_ALL=C

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
RUN_DIR="${RUN_DIR:-/content/run/kora150m_v50_4k_10b}"
DATA_DIR="${DATA_DIR:-/content/data}"
MANIFEST="${MANIFEST:-${DATA_DIR}/corpus_v2_32k/corpus_v2_manifest.json}"
VAL_DIR="${VAL_DIR:-${DATA_DIR}/val_510m}"
CKPT="${CKPT:-${RUN_DIR}/kora150m_v50_4k_10b.kbin}"
METRICS="${METRICS:-${RUN_DIR}/metrics_g4.jsonl}"
SYNC_DRIVE_DIR="${SYNC_DRIVE_DIR:-}"

BATCH="${BATCH:-24}"
SEQ="${SEQ:-4096}"
ACCUM="${ACCUM:-2}"
CE_CHUNK="${CE_CHUNK:-2048}"
TOTAL_STEPS="${TOTAL_STEPS:-50862}"
STOP_AT_STEP="${STOP_AT_STEP:-50862}"
EVAL_EVERY="${EVAL_EVERY:-1000}"
SAVE_EVERY_MINS="${SAVE_EVERY_MINS:-15}"
SEED="${SEED:-4829}"

if [[ ! -f "${MANIFEST}" ]]; then
    echo "ERROR: Missing corpus manifest: ${MANIFEST}" >&2
    exit 1
fi
if [[ ! -d "${VAL_DIR}" ]]; then
    echo "ERROR: Missing val_510m directory: ${VAL_DIR}" >&2
    exit 1
fi
if [[ ! -f "${RUN_DIR}/checkpoints/LATEST" ]]; then
    echo "ERROR: Missing checkpoint LATEST pointer in ${RUN_DIR}/checkpoints" >&2
    exit 1
fi

LATEST_GEN="$(tr -d ' \r\n' < "${RUN_DIR}/checkpoints/LATEST")"
GEN_DIR="${RUN_DIR}/checkpoints/${LATEST_GEN}"
MANIFEST_JSON="${GEN_DIR}/manifest.json"
if [[ ! -f "${MANIFEST_JSON}" ]]; then
    echo "ERROR: Missing checkpoint manifest: ${MANIFEST_JSON}" >&2
    exit 1
fi

echo "=== Verifying SHA-256 checksums for ${LATEST_GEN} ==="
python3 - "${GEN_DIR}" "${LATEST_GEN}" <<'PY'
import hashlib, json, sys
from pathlib import Path

gen_dir = Path(sys.argv[1])
gen_name = sys.argv[2]
m = json.loads((gen_dir / "manifest.json").read_text(encoding="utf-8"))
failed = []
for fname, key in (
    ("model.kbin", "model_sha256"),
    ("optim.kbin", "optim_sha256"),
    ("cursor.json", "cursor_sha256"),
):
    expected = m.get(key, "")
    path = gen_dir / fname
    if not path.is_file():
        print(f"  MISSING {fname}", file=sys.stderr)
        failed.append(fname)
        continue
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    actual = h.hexdigest()
    ok = actual == expected
    print(f"  {fname}: {'PASS' if ok else 'FAIL'} ({actual[:16]}...)")
    if not ok:
        failed.append(fname)
if failed:
    print("ERROR: SHA-256 mismatch detected. Re-download the affected file(s):", file=sys.stderr)
    for fname in failed:
        print(
            f"  modal volume get --force kora-v50-out "
            f"kora150m_v50_4k_10b/checkpoints/{gen_name}/{fname} {gen_dir / fname}",
            file=sys.stderr,
        )
    sys.exit(1)
PY

export KORA_GPU_BACKEND=cuda
export OMP_NUM_THREADS=4

if [[ ! -x "${SCRIPT_DIR}/target/release/kora-rs-hip" ]]; then
    echo "=== Building kora-rs-hip release binary ==="
    (cd "${SCRIPT_DIR}" && cargo build --release --locked)
fi

BIN="${SCRIPT_DIR}/target/release/kora-rs-hip"

echo "=== Probing CUDA GPU ==="
"${BIN}" --backend cuda probe

echo "=== Auditing GPU kernels on target device ==="
"${BIN}" --backend cuda audit-all

SYNC_PID=""
cleanup() {
    if [[ -n "${SYNC_PID}" ]]; then
        kill "${SYNC_PID}" 2>/dev/null || true
        wait "${SYNC_PID}" 2>/dev/null || true
    fi
    if [[ -n "${SYNC_DRIVE_DIR}" && -f "${SCRIPT_DIR}/sync_drive_ckpt.sh" ]]; then
        bash "${SCRIPT_DIR}/sync_drive_ckpt.sh" backup "${RUN_DIR}" "${SYNC_DRIVE_DIR}" --keep 2 || true
    fi
}
trap cleanup EXIT

if [[ -n "${SYNC_DRIVE_DIR}" && -f "${SCRIPT_DIR}/sync_drive_ckpt.sh" ]]; then
    echo "=== Starting background Drive SHA-256 mirror -> ${SYNC_DRIVE_DIR} ==="
    bash "${SCRIPT_DIR}/sync_drive_ckpt.sh" watch "${RUN_DIR}" "${SYNC_DRIVE_DIR}" --interval 180 --keep 2 &
    SYNC_PID=$!
fi

echo "=== Resuming Kora-150M v5.0 Lean-A Ouro @ 4K to 10.00B tokens ==="
echo "  RUN_DIR      = ${RUN_DIR}"
echo "  RESUME_FROM  = ${LATEST_GEN}"
echo "  EFFECTIVE    = B=${BATCH} x T=${SEQ} x A=${ACCUM} ($((BATCH * SEQ * ACCUM)) tok/step)"
echo "  HORIZON      = ${TOTAL_STEPS} steps (stop_at=${STOP_AT_STEP})"
echo "  MANIFEST     = ${MANIFEST}"

"${BIN}" --backend cuda train \
    --preset kora150m \
    --batch "${BATCH}" \
    --seq "${SEQ}" \
    --accum "${ACCUM}" \
    --steps "${TOTAL_STEPS}" \
    --stop-at-step "${STOP_AT_STEP}" \
    --ce-chunk "${CE_CHUNK}" \
    --loop-passes 2 \
    --adaptive-loop \
    --adaptive-prior-beta 0.05 \
    --adaptive-prior-tau 0.5 \
    --seed "${SEED}" \
    --corpus-v2 "${MANIFEST}" \
    --val-510m "${VAL_DIR}" \
    --eval-every "${EVAL_EVERY}" \
    --log-every 50 \
    --save-ckpt "${CKPT}" \
    --resume \
    --save-every-mins "${SAVE_EVERY_MINS}" \
    --metrics-jsonl "${METRICS}"
