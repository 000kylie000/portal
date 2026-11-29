#!/usr/bin/env bash
# KYL visualisation portal.
#
#   bash portal.sh up       # start each project page, then the portal
#   bash portal.sh start    # portal only
#   bash portal.sh stop
#   bash portal.sh status
set -euo pipefail

HERE="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
KYL="$(cd -- "$HERE/.." && pwd)"
PORT="${KYL_PORTAL_PORT:-5730}"
HOST="${KYL_PORTAL_HOST:-127.0.0.1}"
PYTHON="${PYTHON_BIN:-python3}"
RUNTIME="$HERE/runtime"
PID_FILE="$RUNTIME/portal.pid"
LOG_FILE="$RUNTIME/portal.log"
D2E_PY="$KYL/d2e/.python/bin/python3.12"
D2E_SITE="$KYL/d2e/.venv/lib/python3.12/site-packages"
mkdir -p "$RUNTIME"

running() { [[ -f "$PID_FILE" ]] && kill -0 "$(cat "$PID_FILE")" 2>/dev/null; }

listening() {
  curl --noproxy '*' -fsS -o /dev/null --max-time 2 "http://127.0.0.1:${1}${2}" 2>/dev/null
}

start_backend() {
  local name="$1" port="$2" health="$3" workdir="$4"
  shift 4
  local pidfile="$RUNTIME/$name.pid"
  local logfile="$RUNTIME/$name.log"
  if listening "$port" "$health"; then
    echo "$name already listening on $port"
    return 0
  fi
  if [[ -f "$pidfile" ]] && kill -0 "$(cat "$pidfile")" 2>/dev/null; then
    echo "$name is starting (pid $(cat "$pidfile")); log: $logfile"
    return 0
  fi
  echo "starting $name on $port"
  (
    cd "$workdir"
    setsid "$@" >>"$logfile" 2>&1 < /dev/null &
    echo $! >"$pidfile"
  )
}

start_projects() {
  start_backend camera 5691 / "$KYL/h3_camera_test/visualize" \
    "$PYTHON" server.py --host 127.0.0.1 --port 5691
  start_backend vidscan 5681 /healthz "$KYL/vidscan_visualize" \
    "$PYTHON" server/visualize_vidscan.py --port 5681
  start_backend idm 5680 / "$KYL/d2e/vis_web" \
    bash -c 'cd "$1" && PYTHONPATH="$2" exec "$3" visualize_idm.py --port 5680' _ \
    "$KYL/d2e/vis_web" "$D2E_SITE" "$D2E_PY"
  start_backend d2e 5700 / "$KYL/d2e" \
    bash -c 'cd "$1" && PYTHON="$2" exec bash ./run_vis.sh' _ \
    "$KYL/d2e" "$D2E_PY"
  start_backend wdm 5686 / "$KYL/wdm_vpt/demo" \
    bash ./run.sh
  start_backend wdm-sync 5690 / "$KYL/wdm_vpt/demo_server" \
    bash ./run.sh
  start_backend whitebox 5687 /api/health "$KYL/h3_camera_test/threejs_h3data" \
    "$PYTHON" server/serve.py --port 5687

  local name port health
  for spec in "camera 5691 /" "vidscan 5681 /healthz" "idm 5680 /" "d2e 5700 /" "wdm 5686 /" "wdm-sync 5690 /" "whitebox 5687 /api/health"; do
    read -r name port health <<<"$spec"
    local ready=0
    for _ in $(seq 1 60); do
      if listening "$port" "$health"; then
        echo "$name ready: http://127.0.0.1:$port/"
        ready=1
        break
      fi
      sleep 0.5
    done
    if [[ "$ready" -ne 1 ]]; then
      echo "$name did not become ready; see $RUNTIME/$name.log" >&2
    fi
  done
}

stop_pidfile() {
  local pidfile="$1"
  [[ -f "$pidfile" ]] || return 0
  local pid
  pid="$(cat "$pidfile")"
  if kill -0 "$pid" 2>/dev/null; then
    kill "$pid" 2>/dev/null || true
    for _ in $(seq 1 20); do
      kill -0 "$pid" 2>/dev/null || break
      sleep 0.2
    done
    kill -0 "$pid" 2>/dev/null && kill -9 "$pid" 2>/dev/null || true
  fi
  rm -f "$pidfile"
}

start_portal() {
  if running; then
    echo "KYL portal already running: http://127.0.0.1:$PORT"
    return 0
  fi
  cd "$HERE"
  setsid env KYL_PORTAL_HOST="$HOST" KYL_PORTAL_PORT="$PORT" "$PYTHON" -u app.py >>"$LOG_FILE" 2>&1 < /dev/null &
  echo $! >"$PID_FILE"
  for _ in $(seq 1 40); do
    if curl --noproxy '*' -fsS "http://127.0.0.1:$PORT/api/health" 2>/dev/null | grep -q '"app":"kyl-portal"'; then
      echo "KYL portal started: http://127.0.0.1:$PORT"
      return 0
    fi
    sleep 0.25
  done
  echo "portal did not become ready; see $LOG_FILE" >&2
  return 1
}

stop_portal() {
  if ! running; then
    rm -f "$PID_FILE"
    echo "KYL portal not running"
    return 0
  fi
  stop_pidfile "$PID_FILE"
  echo "KYL portal stopped"
}

stop_projects() {
  local name
  for name in camera vidscan idm d2e wdm wdm-sync whitebox; do
    stop_pidfile "$RUNTIME/$name.pid"
  done
  echo "project pages stopped"
}

status() {
  if running; then
    echo "KYL portal running (pid $(cat "$PID_FILE")): http://127.0.0.1:$PORT"
  else
    echo "KYL portal stopped"
  fi
  curl --noproxy '*' -fsS "http://127.0.0.1:$PORT/api/projects" 2>/dev/null \
    | "$PYTHON" -c 'import json,sys
try:
    data=json.load(sys.stdin)
except Exception:
    raise SystemExit(0)
for item in data:
    mark="up" if item.get("status",{}).get("up") else "down"
    print("  %-4s  %-12s  %s" % (mark, item["mount"], item["title"]))' || true
}

case "${1:-status}" in
  up) start_projects; start_portal ;;
  start) start_portal ;;
  stop) stop_portal; stop_projects ;;
  stop-portal) stop_portal ;;
  restart) stop_portal || true; start_portal ;;
  status) status ;;
  *) echo "usage: $0 {up|start|stop|stop-portal|restart|status}" >&2; exit 2 ;;
esac
