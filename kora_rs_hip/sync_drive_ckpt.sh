#!/usr/bin/env bash
# Crash-safe SHA-256 checkpoint mirror between fast local NVMe and persistent storage (e.g. Google Drive).
set -euo pipefail
export LC_ALL=C

usage() {
  cat <<'HELP'
Usage:
  bash sync_drive_ckpt.sh backup  LOCAL_RUN_DIR REMOTE_RUN_DIR [--keep 2]
  bash sync_drive_ckpt.sh restore REMOTE_RUN_DIR LOCAL_RUN_DIR
  bash sync_drive_ckpt.sh watch   LOCAL_RUN_DIR REMOTE_RUN_DIR [--interval 120] [--keep 2]

Copies only committed SHA-256-verified checkpoint generations (checkpoints/step_* + LATEST)
plus metrics.jsonl, train.log and model_best.kbin. Never writes directly into live training files.
HELP
}

die() { printf 'Error: %s\n' "$*" >&2; exit 2; }

sha256_of() {
  if command -v sha256sum >/dev/null 2>&1; then
    sha256sum -- "$1" | awk '{print $1}'
  elif command -v shasum >/dev/null 2>&1; then
    shasum -a 256 -- "$1" | awk '{print $1}'
  else
    die "sha256sum or shasum is required"
  fi
}

json_hex_field() {
  local file=$1 key=$2
  awk -v k="\"$key\"" '
    index($0, k) {
      sub(".*" k "[[:space:]]*:[[:space:]]*\"", "")
      sub("\".*", "")
      print
      exit
    }
  ' "$file"
}

verify_gen() {
  local dir=$1
  local manifest=$dir/manifest.json
  [[ -f $manifest ]] || return 1
  local key fname expected actual
  for pair in "model_sha256:model.kbin" "optim_sha256:optim.kbin" "cursor_sha256:cursor.json"; do
    key=${pair%%:*}
    fname=${pair#*:}
    expected=$(json_hex_field "$manifest" "$key")
    [[ $expected =~ ^[0-9a-f]{64}$ ]] || return 1
    [[ -f $dir/$fname ]] || return 1
    actual=$(sha256_of "$dir/$fname")
    [[ $actual == "$expected" ]] || return 1
  done
  return 0
}

valid_gen_name() {
  [[ $1 =~ ^step_[0-9]{9}$ ]]
}

copy_atomic_file() {
  local src=$1 dst=$2
  [[ -f $src ]] || return 0
  local tmp="${dst}.sync.$$.tmp"
  cp -f -- "$src" "$tmp"
  mv -f -- "$tmp" "$dst"
}

prune_remote_gens() {
  local ckpt_root=$1 keep=$2 current=$3
  ((keep > 0)) || return 0
  local -a gens=()
  local d name
  for d in "$ckpt_root"/step_*; do
    [[ -d $d ]] || continue
    name=$(basename -- "$d")
    valid_gen_name "$name" || continue
    gens+=("$name")
  done
  local count=${#gens[@]}
  ((count > keep)) || return 0
  IFS=$'\n' read -r -d '' -a sorted < <(printf '%s\n' "${gens[@]}" | sort && printf '\0') || true
  local drop=$((count - keep)) i
  for ((i = 0; i < drop; i++)); do
    if [[ ${sorted[i]} != "$current" ]]; then
      rm -rf -- "$ckpt_root/${sorted[i]}"
    fi
  done
}

do_backup() {
  local src_root=$1 dst_root=$2 keep=$3
  local latest_file=$src_root/checkpoints/LATEST
  [[ -f $latest_file ]] || { printf 'No committed checkpoint yet in %s\n' "$src_root"; return 0; }
  local gen
  gen=$(tr -d ' \t\r\n' < "$latest_file")
  valid_gen_name "$gen" || die "invalid LATEST generation name: $gen"
  local src_gen=$src_root/checkpoints/$gen
  verify_gen "$src_gen" || die "source generation failed SHA-256 verification: $src_gen"

  mkdir -p -- "$dst_root/checkpoints"
  local dst_gen=$dst_root/checkpoints/$gen
  if [[ -d $dst_gen ]] && verify_gen "$dst_gen"; then
    printf 'Remote generation %s already verified.\n' "$gen"
  else
    local stage="$dst_root/checkpoints/${gen}.sync.$$.tmp"
    rm -rf -- "$stage"
    mkdir -p -- "$stage"
    cp -f -- "$src_gen/manifest.json" "$src_gen/cursor.json" "$src_gen/model.kbin" "$src_gen/optim.kbin" "$stage/"
    if ! verify_gen "$stage"; then
      rm -rf -- "$stage"
      die "staged remote generation failed SHA-256 verification: $stage"
    fi
    rm -rf -- "$dst_gen"
    mv -- "$stage" "$dst_gen"
    printf 'Backed up and verified %s -> %s\n' "$gen" "$dst_gen"
  fi

  local latest_tmp="$dst_root/checkpoints/LATEST.sync.$$.tmp"
  printf '%s\n' "$gen" > "$latest_tmp"
  mv -f -- "$latest_tmp" "$dst_root/checkpoints/LATEST"

  copy_atomic_file "$src_root/metrics.jsonl" "$dst_root/metrics.jsonl"
  copy_atomic_file "$src_root/train.log" "$dst_root/train.log"
  if [[ -f $src_root/model_best.kbin ]]; then
    local src_best_sha dst_best_sha=""
    src_best_sha=$(sha256_of "$src_root/model_best.kbin")
    if [[ -f $dst_root/model_best.kbin ]]; then
      dst_best_sha=$(sha256_of "$dst_root/model_best.kbin")
    fi
    if [[ $src_best_sha != "$dst_best_sha" ]]; then
      copy_atomic_file "$src_root/model_best.kbin" "$dst_root/model_best.kbin"
    fi
  fi
  prune_remote_gens "$dst_root/checkpoints" "$keep" "$gen"
}

do_restore() {
  local remote_root=$1 local_root=$2
  [[ -d $remote_root/checkpoints ]] || die "no checkpoints directory in $remote_root"

  local -a candidates=()
  if [[ -f $remote_root/checkpoints/LATEST ]]; then
    local latest
    latest=$(tr -d ' \t\r\n' < "$remote_root/checkpoints/LATEST")
    if valid_gen_name "$latest" && [[ -d $remote_root/checkpoints/$latest ]]; then
      candidates+=("$latest")
    fi
  fi
  local d name
  local -a all_gens=()
  for d in "$remote_root/checkpoints"/step_*; do
    [[ -d $d ]] || continue
    name=$(basename -- "$d")
    valid_gen_name "$name" || continue
    all_gens+=("$name")
  done
  if ((${#all_gens[@]})); then
    IFS=$'\n' read -r -d '' -a rev_gens < <(printf '%s\n' "${all_gens[@]}" | sort -r && printf '\0') || true
    for name in "${rev_gens[@]}"; do
      if [[ ${candidates[0]:-} != "$name" ]]; then
        candidates+=("$name")
      fi
    done
  fi

  local chosen=""
  for name in "${candidates[@]}"; do
    if verify_gen "$remote_root/checkpoints/$name"; then
      chosen=$name
      break
    else
      printf 'Warning: skipping damaged remote generation %s\n' "$name" >&2
    fi
  done
  [[ -n $chosen ]] || die "no SHA-256-verified checkpoint generation found in $remote_root"

  mkdir -p -- "$local_root/checkpoints"
  local stage="$local_root/checkpoints/${chosen}.restore.$$.tmp"
  rm -rf -- "$stage"
  mkdir -p -- "$stage"
  cp -f -- "$remote_root/checkpoints/$chosen/manifest.json" \
           "$remote_root/checkpoints/$chosen/cursor.json" \
           "$remote_root/checkpoints/$chosen/model.kbin" \
           "$remote_root/checkpoints/$chosen/optim.kbin" "$stage/"
  if ! verify_gen "$stage"; then
    rm -rf -- "$stage"
    die "restored generation failed SHA-256 verification: $chosen"
  fi
  rm -rf -- "$local_root/checkpoints/$chosen"
  mv -- "$stage" "$local_root/checkpoints/$chosen"

  local latest_tmp="$local_root/checkpoints/LATEST.restore.$$.tmp"
  printf '%s\n' "$chosen" > "$latest_tmp"
  mv -f -- "$latest_tmp" "$local_root/checkpoints/LATEST"
  copy_atomic_file "$local_root/checkpoints/$chosen/model.kbin" "$local_root/model.kbin"
  copy_atomic_file "$remote_root/metrics.jsonl" "$local_root/metrics.jsonl"
  copy_atomic_file "$remote_root/train.log" "$local_root/train.log"
  copy_atomic_file "$remote_root/model_best.kbin" "$local_root/model_best.kbin"
  printf 'Restored verified generation %s -> %s\n' "$chosen" "$local_root"
}

(($# >= 1)) || { usage; exit 2; }
cmd=$1
shift
case $cmd in
  -h|--help) usage; exit 0 ;;
  backup)
    (($# >= 2)) || die "backup requires LOCAL_RUN_DIR REMOTE_RUN_DIR"
    src=$1 dst=$2 keep=2
    shift 2
    while (($#)); do
      case $1 in
        --keep)
          [[ ${2:-} =~ ^[1-9][0-9]*$ ]] || die "--keep requires a positive integer"
          keep=$2; shift 2 ;;
        *) die "unknown option $1" ;;
      esac
    done
    do_backup "$src" "$dst" "$keep" ;;
  restore)
    (($# == 2)) || die "restore requires REMOTE_RUN_DIR LOCAL_RUN_DIR"
    do_restore "$1" "$2" ;;
  watch)
    (($# >= 2)) || die "watch requires LOCAL_RUN_DIR REMOTE_RUN_DIR"
    src=$1 dst=$2 interval=120 keep=2
    shift 2
    while (($#)); do
      case $1 in
        --interval)
          [[ ${2:-} =~ ^[1-9][0-9]*$ ]] || die "--interval requires a positive integer"
          interval=$2; shift 2 ;;
        --keep)
          [[ ${2:-} =~ ^[1-9][0-9]*$ ]] || die "--keep requires a positive integer"
          keep=$2; shift 2 ;;
        *) die "unknown option $1" ;;
      esac
    done
    last_synced=""
    while true; do
      if [[ -f $src/checkpoints/LATEST ]]; then
        cur=$(tr -d ' \t\r\n' < "$src/checkpoints/LATEST")
        if valid_gen_name "$cur" && [[ $cur != "$last_synced" ]]; then
          if do_backup "$src" "$dst" "$keep"; then
            last_synced=$cur
          fi
        fi
      fi
      sleep "$interval"
    done ;;
  *) die "unknown command $cmd (use backup | restore | watch)" ;;
esac
