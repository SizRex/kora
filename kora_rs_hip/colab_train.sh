#!/usr/bin/env bash
# Single-device Colab / Modal launcher. Run with bash colab_train.sh --help.
set -euo pipefail
export LC_ALL=C

usage() {
  cat <<'HELP'
Usage:
  bash colab_train.sh --stage bench --corpus manifest.json [--cu-per-hour 18.05] [--compare]
  bash colab_train.sh --corpus manifest.json [--val-510m DIR] [--stop-at-step 1000]
  bash colab_train.sh --stage sft --ksft train.ksft [--ksft more.ksft] [--val-ksft val.ksft]
                      [--load-ckpt model.kbin] [--steps 1000]

  --preset flagship510m|kora150m|arena25m     Default flagship510m
  --stage bench|pretrain|sft                 Default pretrain
  --out-dir DIR                              Default /content/kora_runs/<preset>
  --steps N                                  Pretrain (305176 / 457764 / 20) or SFT (2000)
  --stop-at-step N                           Absolute session end, keep --steps fixed
  --batch N --accum N --ce-chunk N           Override individual GPU defaults
  --grad-ckpt | --no-grad-ckpt               Override activation checkpointing
  --adaptive-loop                            Enable Ouro adaptive loop passes
  --save-every-mins M --save-every N         Defaults 15 and 1000 (0 disables each)
  --eval-every N                             Default 500 (0 disables periodic eval)
  --verify-shards-sha256                     Verify CorpusV2 shards before training
  --skip-bootstrap                           Use the existing release binary
  --dry-run                                  Print commands without building or training
  --help                                     Show this message

Bench runs 12 steps without saving or resuming. --compare adds a B4 A4 run
to flagship B8 A2. Supply --cu-per-hour for CU projections. To simulate an
80 GiB GPU offline, set KORA_GPU_VRAM_MIB=81920 before the command.
Use persistent storage for --out-dir across sessions. SFT checkpoints live
under its sft/ subdirectory. A verified resume takes priority over --load-ckpt.
Keep batch, accumulation, CE chunk and checkpointing fixed across resumes.
With --batch alone, accumulation preserves the token count when possible.
Otherwise the GPU tier's accumulation is retained. Check tokens/step.
HELP
}

die() { printf 'Error: %s\n' "$*" >&2; exit 2; }
print_cmd() { printf '%q' "$1"; shift; if (($#)); then printf ' %q' "$@"; fi; }
run() {
  if ((dry_run)); then print_cmd "$@"; printf '\n'; else "$@"; fi
}

preset=flagship510m
stage=pretrain
corpus= val_510m= val_ksft= load_ckpt= out_dir=
steps= stop_at_step= batch= accum= ce_chunk= grad_ckpt= cu_per_hour=
save_every_mins=15 save_every=1000 eval_every=500
skip_bootstrap=0 dry_run=0 verify=0 compare=0 adaptive_loop=0
ksft=()

while (($#)); do
  case $1 in
    -h|--help) usage; exit 0 ;;
    --skip-bootstrap) skip_bootstrap=1 ;;
    --dry-run) dry_run=1 ;;
    --verify-shards-sha256) verify=1 ;;
    --compare) compare=1 ;;
    --adaptive-loop) adaptive_loop=1 ;;
    --grad-ckpt) grad_ckpt=1 ;;
    --no-grad-ckpt) grad_ckpt=0 ;;
    --preset|--stage|--corpus|--val-510m|--ksft|--val-ksft|--out-dir|--load-ckpt|\
    --steps|--stop-at-step|--batch|--accum|--ce-chunk|--save-every-mins|--save-every|--eval-every|--cu-per-hour)
      [[ -n ${2:-} && $2 != --* ]] || die "missing value for $1"
      case $1 in
        --steps|--stop-at-step|--batch|--accum|--ce-chunk)
          [[ $2 =~ ^[1-9][0-9]*$ ]] || die "$1 requires a positive integer" ;;
        --save-every|--eval-every)
          [[ $2 =~ ^[0-9]+$ ]] || die "$1 requires a nonnegative integer" ;;
        --save-every-mins|--cu-per-hour)
          [[ $2 =~ ^([0-9]+([.][0-9]*)?|[.][0-9]+)$ ]] || die "invalid number for $1"
          if [[ $1 == --cu-per-hour && ! $2 =~ [1-9] ]]; then die "$1 must be positive"; fi ;;
      esac
      if [[ $1 == --ksft ]]; then
        ksft+=("$2")
      else
        # The option names above form a closed list of scalar variables.
        key=${1#--}
        printf -v "${key//-/_}" '%s' "$2"
      fi
      shift ;;
    *) die "unknown option $1 (see --help)" ;;
  esac
  shift
done

case $stage in
  pretrain|bench)
    [[ -n $corpus ]] || die "--stage $stage requires --corpus"
    [[ ${#ksft[@]} == 0 && -z $val_ksft ]] || die "--ksft and --val-ksft require --stage sft" ;;
  sft)
    ((${#ksft[@]})) || die "--stage sft requires at least one --ksft"
    [[ -z $corpus && -z $val_510m && $verify == 0 ]] || die "SFT accepts only KSFT data" ;;
  *) die "unknown stage $stage" ;;
esac
[[ $stage == bench || $compare == 0 ]] || die "--compare requires --stage bench"
[[ $stage != bench || -z $stop_at_step ]] || die "bench always runs 12 steps"

script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
target=${CARGO_TARGET_DIR:-target}
[[ $target == /* ]] || target=$script_dir/$target
bin=$target/release/kora-rs-hip
out_dir=${out_dir:-/content/kora_runs/$preset}

# nvidia-smi reports MiB. The engine opens logical device zero.
gpu=unknown
mib=${KORA_GPU_VRAM_MIB:-}
if [[ -n $mib ]]; then
  [[ $mib =~ ^[1-9][0-9]*$ ]] || die "KORA_GPU_VRAM_MIB must be a positive integer"
  gpu=override
else
  device=()
  if [[ -n ${CUDA_VISIBLE_DEVICES:-} ]]; then
    device=(-i "${CUDA_VISIBLE_DEVICES%%,*}")
  fi
  info=$(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader,nounits "${device[@]}" 2>/dev/null || true)
  first=${info%%$'\n'*}
  if [[ $first =~ ^(.+),[[:space:]]*([0-9]+)[[:space:]]*$ ]]; then
    gpu=${BASH_REMATCH[1]}
    mib=${BASH_REMATCH[2]}
  else
    printf 'Warning: VRAM unavailable, using the smallest memory tier.\n' >&2
    mib=0
  fi
fi

seq=4096
auto_ce=2048
auto_grad=0
case $preset in
  flagship510m)
    if [[ $stage == sft ]]; then steps=${steps:-2000}; else steps=${steps:-305176}; fi
    if   ((mib >= 140 * 1024)); then auto_batch=16  # 113.7 GiB
    elif ((mib >=  72 * 1024)); then auto_batch=8   # ~56.2 GiB
    elif ((mib >=  36 * 1024)); then auto_batch=4   # ~32 GiB
    else auto_batch=4; auto_ce=1024; auto_grad=1    # 12.45 GiB
    fi ;;
  kora150m)
    if [[ $stage == sft ]]; then steps=${steps:-2000}; else steps=${steps:-457764}; fi
    if   ((mib >= 72 * 1024)); then auto_batch=16   # ~52 GiB
    elif ((mib >= 36 * 1024)); then auto_batch=8    # ~28 GiB
    else auto_batch=4                               # 14.84 GiB
    fi ;;
  arena25m)
    steps=${steps:-20}
    seq=1024
    auto_batch=8 ;;
  *) die "unknown preset $preset" ;;
esac
batch=${batch:-$auto_batch}
rows=16
if [[ $preset == arena25m ]]; then rows=32; fi
if [[ -z $accum ]]; then
  if ((rows % batch == 0)); then accum=$((rows / batch)); else accum=$((rows / auto_batch)); fi
fi
if ((batch * accum != rows)); then
  printf 'Warning: overrides change tokens/step. Review --steps for the target token count.\n' >&2
fi
ce_chunk=${ce_chunk:-$auto_ce}
grad_ckpt=${grad_ckpt:-$auto_grad}
if ((compare)) && [[ $preset != flagship510m || $batch != 8 || $accum != 2 ]]; then
  die "--compare requires flagship510m with --batch 8 --accum 2"
fi
if [[ -n $stop_at_step ]] && ((stop_at_step > steps)); then die "--stop-at-step exceeds --steps"; fi
printf 'GPU=%s (%s MiB) preset=%s stage=%s B=%s A=%s seq=%s ce=%s grad_ckpt=%s tokens/step=%s\n' \
  "$gpu" "$mib" "$preset" "$stage" "$batch" "$accum" "$seq" "$ce_chunk" "$grad_ckpt" "$((batch * seq * accum))"

command_name=train
data=()
if [[ $stage == sft ]]; then
  command_name=train-sft
  for file in "${ksft[@]}"; do data+=(--ksft "$file"); done
  if [[ -n $val_ksft ]]; then data+=(--val-ksft "$val_ksft"); fi
else
  data=(--corpus-v2 "$corpus")
  if [[ -n $val_510m ]]; then data+=(--val-510m "$val_510m"); fi
  if ((verify)); then data+=(--verify-shards-sha256); fi
fi
if [[ -n $load_ckpt ]]; then data+=(--load-ckpt "$load_ckpt"); fi
if ((grad_ckpt)); then data+=(--grad-ckpt); fi
if ((adaptive_loop)); then data+=(--adaptive-loop); fi
base=("$bin" "$command_name" --preset "$preset" --seq "$seq" --ce-chunk "$ce_chunk" "${data[@]}")

if [[ $stage != bench ]]; then
  # The engine names generations relative to the parent of --save-ckpt.
  checkpoint_dir=$out_dir
  if [[ $stage == sft ]]; then checkpoint_dir=$out_dir/sft; fi
  run mkdir -p -- "$checkpoint_dir"
  if ((dry_run)); then
    run df -BG --output=avail -- "$out_dir"
  else
    free=$(df -BG --output=avail -- "$out_dir" | awk 'NR==2 {sub(/G$/, "", $1); print $1}')
    [[ $free =~ ^[0-9]+$ ]] || die "could not determine available disk space"
    printf 'Available disk space at %s: %s GiB (rounded up)\n' "$out_dir" "$free"
    ((free > 0)) || die "output filesystem is full"
    if ((free < 25)); then
      printf 'Warning: check space for two retained checkpoints, staging and model copies.\n' >&2
    fi
  fi
fi
if ((!skip_bootstrap)); then run bash "$script_dir/colab_bootstrap.sh" probe; fi
((dry_run)) || [[ -x $bin ]] || die "missing executable $bin"

if [[ $stage != bench ]]; then
  cmd=("${base[@]}" --batch "$batch" --accum "$accum" --steps "$steps"
       --save-ckpt "$checkpoint_dir/model.kbin" --resume-if-exists
       --save-every-mins "$save_every_mins" --save-every "$save_every" --eval-every "$eval_every"
       --metrics-jsonl "$checkpoint_dir/metrics.jsonl")
  if [[ -n $stop_at_step ]]; then cmd+=(--stop-at-step "$stop_at_step"); fi
  if ((dry_run)); then
    print_cmd "${cmd[@]}"
    printf ' 2>&1 | tee -a -- %q\n' "$checkpoint_dir/train.log"
  else
    "${cmd[@]}" 2>&1 | tee -a -- "$checkpoint_dir/train.log"
  fi
  exit 0
fi

horizon() {
  awk -v tps="$1" -v rate="$cu_per_hour" 'BEGIN {
    budget = 2000; reserve = 153.5; duty = 0.85
    printf "\n2,000 CU Token Horizon | %.0f steady tok/s | 85%% duty | %.1f CU posttrain reserve\n", tps, reserve
    if (rate > 0) {
      printf "Rate: %s CU/h | Pretrain budget: %.1f CU | Affordable: %.3fB tokens\n",
        rate, budget-reserve, (budget-reserve)/rate*3600*tps*duty/1e9
    } else print "Supply --cu-per-hour for CU costs and budget fit."
    printf "%8s %12s %14s %14s %8s\n", "Tokens", "Wall hours", "Pretrain CU", "Total CU", "Fits"
    for (b=10; b<=30; b+=10) {
      hours = b*1e9/(tps*duty*3600)
      cost = hours*rate
      printf "%7dB %12.3f ", b, hours
      if (rate > 0) printf "%14.2f %14.2f %8s\n", cost, cost+reserve, (cost+reserve <= budget ? "yes" : "no")
      else printf "%14s %14s %8s\n", "-", "-", "-"
    }
  }'
}

# Keep the last pipeline component in this shell. Stream both output channels
# and use only this run's summary (steps 3-12), never a peak or stale log.
shopt -s lastpipe
benchmark() {
  local line
  local -a cmd=("${base[@]}" --batch "$1" --accum "$2" --steps 12 --log-every 1)
  printf '\nBenchmark B=%s A=%s (2 warmup + 10 steady steps)\n' "$1" "$2"
  if ((dry_run)); then run "${cmd[@]}"; return; fi
  steady=
  "${cmd[@]}" 2>&1 | while IFS= read -r line; do
    printf '%s\n' "$line"
    if [[ $line == '=== SUMMARY | '* && $line =~ steady=([0-9]+)[[:space:]]tok/s ]]; then
      steady=${BASH_REMATCH[1]}
    fi
  done
  [[ $steady =~ ^[1-9][0-9]*$ ]] || die "missing or invalid steady tok/s in trainer summary"
  horizon "$steady"
}

benchmark "$batch" "$accum"
if ((compare)); then
  first_rate=${steady:-}
  benchmark 4 4
  if ((!dry_run)); then
    if ((steady > first_rate)); then winner='--batch 4 --accum 4'; else winner='--batch 8 --accum 2'; fi
    printf 'Recommended pretrain options: %s (B8: %s tok/s, B4: %s tok/s)\n' "$winner" "$first_rate" "$steady"
  fi
fi
