"""Read-only WDDM checks. Distinguish requeued WER reports by dump date."""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import subprocess
from pathlib import Path

from rocm_kernels_pass3 import WORK, check, dump

START = "2026-12-24T23:50:29Z"


def windows_status(since=START):
    start = dt.datetime.fromisoformat(since)
    check(start.tzinfo is not None, "UTC offset required")
    command = r"""
$ErrorActionPreference='Stop'
[Console]::OutputEncoding=[System.Text.Encoding]::UTF8
$since=[datetime]::Parse($env:KORA_P3_START).ToLocalTime()
$null=Get-WinEvent -ListLog Application
$null=Get-WinEvent -ListLog System
$events=Get-WinEvent -FilterHashtable @{LogName='System';Id=4101;StartTime=$since} -ErrorAction SilentlyContinue
$wer=Get-WinEvent -FilterHashtable @{LogName='Application';Id=1001;StartTime=$since} -ErrorAction SilentlyContinue | Where-Object {$_.Message -match 'LiveKernelEvent|WATCHDOG'}
$reports=$wer | ForEach-Object {
    if($_.Message -match '(?i)([a-z0-9_]+)-(\d{8}-\d{4})\.dmp') { "$($Matches[2]) $($Matches[1])" }
    else { 'unknown' }
}
$recent = @($reports | Where-Object {$_ -ge $since.ToString('yyyyMMdd-HHmm')})
$workers=Get-CimInstance Win32_Process -Filter "Name='python.exe' OR Name='pythonw.exe'" |
    Where-Object {$_.ProcessId -ne [int]$env:KORA_P3_PID -and $_.CommandLine -match '(?:bench_rocm_pass3|train_rocm_pass3|check_rocm_pass3|verify_pass3|components_pass3|profile_pass3|quality_pass3|replay_pass3|smoke_pass3|stability_pass3)\.py'}
@{since=$since.ToString('o'); until=(Get-Date).ToString('o'); display_resets=@($events|Where-Object {$_}).Count; wer_queued=@($reports).Count; latest_dump=($reports|Sort-Object|Select-Object -Last 1); new_reports=$recent; lab_processes=@($workers|ForEach-Object {$_.ProcessId})} | ConvertTo-Json -Compress
"""
    p = subprocess.run(
        ["powershell.exe", "-NoProfile", "-NonInteractive", "-Command", command],
        env=dict(os.environ, KORA_P3_START=start.isoformat(), KORA_P3_PID=str(os.getpid())),
        cwd=WORK.parent,
        creationflags=subprocess.CREATE_NO_WINDOW,
        capture_output=True,
        timeout=30,
        check=True,
    )
    row = json.loads(p.stdout.decode("utf-8-sig"))
    check(row["display_resets"] == 0 and not row["new_reports"], ("new WDDM incident", row))
    return row


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--since", default=START)
    p.add_argument("--out", type=Path, default=WORK / "windows.json")
    args = p.parse_args()
    status = windows_status(args.since)
    print(status)
    dump(args.out, status)
