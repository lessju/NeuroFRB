#!/usr/bin/env bash
# Run a command and kill it if its process tree exceeds a RAM percentage.
# Ctrl-C / SIGTERM also cleanly kills the entire process tree.
#
# Usage:
#   ./scripts/ram_guard.sh <max_pct> [--interval N] <command ...>
#
# Arguments:
#   max_pct     Maximum allowed RAM as a percentage of total physical RAM (integer).
#   --interval  Check interval in seconds (default: 5).
#
# Exit codes:
#   Passes through the wrapped command's exit code on normal exit.
#   Exits 1 if killed due to RAM threshold.
#   Exits 130 if killed via Ctrl-C / SIGINT.

# No -e: we do our own error handling so kill failures don't abort cleanup.
set -uo pipefail

# --- Parse arguments ---
MAX_PCT=${1:?Usage: ram_guard.sh <max_pct> [--interval N] <command ...>}
shift

INTERVAL=5
if [[ "${1:-}" == "--interval" ]]; then
    INTERVAL=${2:?--interval requires a value}
    shift 2
elif [[ "${1:-}" =~ ^[0-9]+$ ]]; then
    INTERVAL=$1
    shift
fi

if [[ $# -eq 0 ]]; then
    echo "Error: no command specified" >&2
    exit 1
fi

CMD_PID=""   # set after launch; used by _cleanup

# --- Helpers ---

# Recursively collect all PIDs in the process tree rooted at $1.
_all_pids() {
    local root=$1
    echo "$root"
    local children
    children=$(pgrep -P "$root" 2>/dev/null) || true
    for child in $children; do
        _all_pids "$child"
    done
}

# Sum the RSS (kB) of all live PIDs in the process tree rooted at $1.
_tree_rss_kb() {
    local root=$1
    local total=0
    for pid in $(_all_pids "$root"); do
        local rss
        rss=$(awk '/^VmRSS/{print $2; exit}' "/proc/$pid/status" 2>/dev/null) || continue
        total=$(( total + rss ))
    done
    echo "$total"
}

# Send SIGTERM to the whole tree, wait briefly, then SIGKILL survivors.
_kill_tree() {
    local root=$1
    local pids
    pids=$(_all_pids "$root" 2>/dev/null) || true
    [[ -z "$pids" ]] && return

    # Terminate leaves first (reverse order) to avoid SIGCHLD floods
    for pid in $(printf '%s\n' $pids | tac); do
        kill -TERM "$pid" 2>/dev/null || true
    done
    sleep 1
    for pid in $(printf '%s\n' $pids | tac); do
        kill -KILL "$pid" 2>/dev/null || true
    done
}

# Trap handler: fired on Ctrl-C (SIGINT) or SIGTERM.
_cleanup() {
    local sig=${1:-INT}
    echo "" >&2
    echo "[ram_guard] SIG${sig} received — killing process tree (PID ${CMD_PID:-?})..." >&2
    if [[ -n "$CMD_PID" ]]; then
        _kill_tree "$CMD_PID"
    fi
    echo "[ram_guard] Done." >&2
    # 130 = 128 + SIGINT, conventional for Ctrl-C termination
    exit 130
}

trap '_cleanup INT'  INT
trap '_cleanup TERM' TERM

# --- Setup ---

TOTAL_KB=$(awk '/^MemTotal/{print $2}' /proc/meminfo)
TOTAL_MB=$(( TOTAL_KB / 1024 ))
LIMIT_KB=$(( TOTAL_KB * MAX_PCT / 100 ))
LIMIT_MB=$(( LIMIT_KB / 1024 ))

echo "[ram_guard] Total RAM: ${TOTAL_MB} MB  |  Limit: ${MAX_PCT}% = ${LIMIT_MB} MB  |  Interval: ${INTERVAL}s"
echo "[ram_guard] Command: $*"

# Launch in background; job control (set -m) is intentionally OFF so the child
# stays in our process group — the trap + _kill_tree handle cleanup instead.
"$@" &
CMD_PID=$!

echo "[ram_guard] PID $CMD_PID started"

# --- Monitor loop ---
while kill -0 "$CMD_PID" 2>/dev/null; do
    sleep "$INTERVAL" || true   # sleep interrupted by signal is OK

    # Re-check: process may have exited during sleep
    kill -0 "$CMD_PID" 2>/dev/null || break

    RSS_KB=$(_tree_rss_kb "$CMD_PID")
    RSS_MB=$(( RSS_KB / 1024 ))
    PCT=$(( RSS_KB * 100 / TOTAL_KB ))

    printf "[ram_guard] RSS: %d MB / %d MB (%d%%)\n" "$RSS_MB" "$LIMIT_MB" "$PCT"

    if [[ "$PCT" -ge "$MAX_PCT" ]]; then
        echo "[ram_guard] *** RAM ${PCT}% >= threshold ${MAX_PCT}% — killing process tree ***" >&2
        _kill_tree "$CMD_PID"
        echo "[ram_guard] Killed." >&2
        exit 1
    fi
done

wait "$CMD_PID"
EXIT_CODE=$?
echo "[ram_guard] Process exited with code $EXIT_CODE"
exit "$EXIT_CODE"
