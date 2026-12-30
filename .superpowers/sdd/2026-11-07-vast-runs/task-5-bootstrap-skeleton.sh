destroy() {
    python3 -c 'pass  # the Task 0 DELETE, 5 tries until success' && { sleep 600 & wait $!; }
}
on_signal() {
    if [ -n "${WORK:-}" ]; then
        kill -TERM "$WORK" 2>/dev/null
        for _ in $(seq 60); do kill -0 "$WORK" 2>/dev/null || break; /bin/sleep 1; done
    fi
    exit 143
}
trap destroy EXIT
trap on_signal TERM INT HUP
MARKER=${DELUGE_MARKER:-/tmp/deluge-started}
if [ -e "$MARKER" ]; then echo "restart: not working again"; exit 0; fi
: > "$MARKER"
timeout --kill-after=5m 600m bash -c 'fetch; install; python3 -m deluge.vast.host' &
WORK=$!
wait "$WORK"
