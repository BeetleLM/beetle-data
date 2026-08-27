#!/usr/bin/env bash
# ram_monitor.sh — background RAM watchdog.
#
# Polls memory every $INTERVAL seconds. If used RAM crosses $RAM_ABORT_GB
# (default 110 GB on a ~128 GB box), it sends SIGTERM to the supervised PID
# (the launcher) so the run shuts down cleanly instead of being killed by
# the kernel OOM-killer (which can leave parquet writes half-committed and
# zombie children).
#
# Logs every minute even when nothing is wrong, so you have a trail to
# correlate with the launcher log on post-mortem.
#
# Usage:
#   scripts/ram_monitor.sh <pid> <log_file> [<abort_gb>] [<warn_gb>] [<interval_s>]
#
# Examples:
#   scripts/ram_monitor.sh $$ logs/ram.log 110 95 30
#
# Exits when the supervised PID exits.

set -euo pipefail

PID="${1:?missing pid}"
LOG="${2:?missing log path}"
ABORT_GB="${3:-110}"
WARN_GB="${4:-95}"
INTERVAL="${5:-30}"

mkdir -p "$(dirname "$LOG")"

ts() { date -u +"%Y-%m-%dT%H:%M:%SZ"; }

echo "[$(ts)] ram_monitor: pid=$PID abort=${ABORT_GB} GB warn=${WARN_GB} GB interval=${INTERVAL}s" \
    | tee -a "$LOG"

last_log=0
while kill -0 "$PID" 2>/dev/null; do
    # MemTotal/MemAvailable are kB; used = (total - available) / 1024^2 → GB
    read -r total avail <<< "$(awk '
        /^MemTotal:/     {t=$2}
        /^MemAvailable:/ {a=$2}
        END              {print t, a}
    ' /proc/meminfo)"
    used_kb=$(( total - avail ))
    used_gb=$(( used_kb / 1024 / 1024 ))

    now=$(date +%s)
    if (( used_gb >= ABORT_GB )); then
        echo "[$(ts)] ram_monitor ABORT: used=${used_gb} GB ≥ abort=${ABORT_GB} GB; SIGTERM → $PID" \
            | tee -a "$LOG"
        kill -TERM "$PID" 2>/dev/null || true
        sleep 30
        if kill -0 "$PID" 2>/dev/null; then
            echo "[$(ts)] ram_monitor: pid still alive after 30s, sending SIGKILL" \
                | tee -a "$LOG"
            kill -KILL "$PID" 2>/dev/null || true
        fi
        exit 0
    elif (( used_gb >= WARN_GB )); then
        echo "[$(ts)] ram_monitor WARN: used=${used_gb} GB (warn=${WARN_GB})" \
            | tee -a "$LOG"
    elif (( now - last_log >= 60 )); then
        echo "[$(ts)] ram_monitor: used=${used_gb} GB / total=$(( total / 1024 / 1024 )) GB" \
            >> "$LOG"
        last_log=$now
    fi

    sleep "$INTERVAL"
done

echo "[$(ts)] ram_monitor: supervised pid $PID gone, exiting." | tee -a "$LOG"
