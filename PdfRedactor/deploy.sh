#!/usr/bin/env bash
# Toggle the local PDF Redactor API on/off with one command.
#
#   ./deploy.sh              # start if stopped, stop if running (default toggle)
#   ./deploy.sh status       # show what is running
#   ./deploy.sh logs         # tail the log
#   ./deploy.sh restart      # stop, then start
#   ./deploy.sh foreground   # run in this terminal (Ctrl-C to stop)
#   ./deploy.sh service      # toggle the systemd --user service
#   ./deploy.sh docker       # toggle the Docker container
#   ./deploy.sh check        # prerequisites only, no start/stop
#
# Useful flags (used when starting):
#   --pull-model        pull OLLAMA_MODEL if missing locally
#   --start-ollama      start `ollama serve` in the background if unreachable
#   --skip-install      reuse the existing .venv without running pip
#   --host HOST         bind address    (default: 127.0.0.1)
#   --port PORT         bind port       (default: 8000)
#   --model MODEL       Ollama model    (default: $OLLAMA_MODEL or llama3.1:8b)

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

VENV_DIR="${VENV_DIR:-$SCRIPT_DIR/.venv}"
PID_FILE="$SCRIPT_DIR/.pdf-redactor.pid"
LOG_DIR="$SCRIPT_DIR/logs"
LOG_FILE="$LOG_DIR/pdf-redactor.log"
UNIT_NAME="pdf-redactor.service"

HOST="${HOST:-127.0.0.1}"
PORT="${PORT:-8000}"
OLLAMA_HOST="${OLLAMA_HOST:-http://localhost:11434}"
MODEL="${OLLAMA_MODEL:-llama3.1:8b}"

ACTION="toggle"
PULL_MODEL=0
START_OLLAMA=0
SKIP_INSTALL=0

log()  { printf '\033[0;36m[deploy]\033[0m %s\n' "$*"; }
warn() { printf '\033[0;33m[warn]\033[0m %s\n' "$*" >&2; }
die()  { printf '\033[0;31m[error]\033[0m %s\n' "$*" >&2; exit 1; }
usage() { awk 'NR > 1 && /^#/ {sub(/^# ?/, ""); print; next} NR > 1 {exit}' "$0"; }

# --------------------------------------------------------------------------- #
# Argument parsing
# --------------------------------------------------------------------------- #

while [ "$#" -gt 0 ]; do
    case "$1" in
        status|logs|restart|foreground|service|docker|check|stop|start)
            ACTION="$1" ;;
        --pull-model)   PULL_MODEL=1 ;;
        --start-ollama) START_OLLAMA=1 ;;
        --skip-install) SKIP_INSTALL=1 ;;
        --host)         HOST="${2:?--host needs a value}"; shift ;;
        --port)         PORT="${2:?--port needs a value}"; shift ;;
        --model)        MODEL="${2:?--model needs a value}"; shift ;;
        -h|--help)      usage; exit 0 ;;
        *)              die "Unknown option: $1 (try --help)" ;;
    esac
    shift
done

# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #

ollama_reachable() {
    curl -fsS --max-time 3 "$OLLAMA_HOST/api/tags" >/dev/null 2>&1
}

model_present() {
    local tags
    tags="$(curl -fsS --max-time 3 "$OLLAMA_HOST/api/tags" 2>/dev/null || true)"
    [ -n "$tags" ] || return 1
    MODEL_LIST="$tags" WANT_MODEL="$MODEL" python3 - <<'PY'
import json, os, sys
name = os.environ["WANT_MODEL"]
try:
    models = json.loads(os.environ["MODEL_LIST"]).get("models", [])
except (ValueError, AttributeError):
    sys.exit(1)
for entry in models:
    tag = str(entry.get("name", ""))
    if tag == name or tag.split(":")[0] == name.split(":")[0]:
        sys.exit(0)
sys.exit(1)
PY
}

api_responding() {
    curl -sS --max-time 2 -o /dev/null "http://127.0.0.1:$PORT/health" 2>/dev/null
}

check_prerequisites() {
    command -v python3 >/dev/null 2>&1 || die "python3 is required"
    local version
    version="$(python3 -c 'import sys; print(f"{sys.version_info[0]}.{sys.version_info[1]}")')"
    [[ "$version" == 3.1[0-9]* || "$version" == 3.10* ]] || die "Python 3.10+ required (found $version)"
    log "Python $version OK"

    if command -v tesseract >/dev/null 2>&1; then
        log "Tesseract OK: $(tesseract --version 2>&1 | head -1)"
    else
        warn "Tesseract not found - scanned PDFs will not be redacted (OCR disabled)"
    fi
}

ensure_env_file() {
    if [ ! -f "$SCRIPT_DIR/.env" ]; then
        log "No .env found - copying .env.example"
        cp "$SCRIPT_DIR/.env.example" "$SCRIPT_DIR/.env"
    fi
    # shellcheck disable=SC1091
    set -a; source "$SCRIPT_DIR/.env"; set +a
    OLLAMA_HOST="${OLLAMA_HOST:-http://localhost:11434}"
    MODEL="${OLLAMA_MODEL:-$MODEL}"
}

setup_venv() {
    if [ "$SKIP_INSTALL" -eq 1 ] && [ -x "$VENV_DIR/bin/python" ]; then
        log "Skipping dependency install (--skip-install)"
        return
    fi
    if [ ! -x "$VENV_DIR/bin/python" ]; then
        log "Creating virtual environment at $VENV_DIR"
        # Reuse system site packages so already-installed PyMuPDF/Pillow etc.
        # are available. Drop the flag for a fully isolated environment.
        python3 -m venv --system-site-packages "$VENV_DIR"
    fi
    log "Installing dependencies"
    "$VENV_DIR/bin/pip" install --quiet -r "$SCRIPT_DIR/requirements.txt"
}

ensure_ollama() {
    if ollama_reachable; then
        log "Ollama reachable at $OLLAMA_HOST"
    else
        warn "Ollama is not reachable at $OLLAMA_HOST"
        if [ "$START_OLLAMA" -eq 1 ] && command -v ollama >/dev/null 2>&1; then
            mkdir -p "$LOG_DIR"
            log "Starting 'ollama serve' in the background (log: logs/ollama.log)"
            nohup ollama serve >"$LOG_DIR/ollama.log" 2>&1 &
            for _ in $(seq 1 30); do
                ollama_reachable && break
                sleep 1
            done
            ollama_reachable || die "Ollama did not start; see $LOG_DIR/ollama.log"
            log "Ollama is now reachable"
        else
            warn "Install/start Ollama, or rerun with --start-ollama"
            return 0
        fi
    fi

    if model_present; then
        log "Model '$MODEL' is available"
    elif [ "$PULL_MODEL" -eq 1 ] && command -v ollama >/dev/null 2>&1; then
        log "Pulling model '$MODEL' (this may take a while)"
        ollama pull "$MODEL"
    else
        warn "Model '$MODEL' is missing; detection will fall back to regexes"
        warn "Fix with: ollama pull '$MODEL'  (or rerun with --pull-model)"
    fi
}

prepare() {
    check_prerequisites
    ensure_env_file
    setup_venv
    ensure_ollama
}

print_urls() {
    printf '\n'
    log "API:    http://$HOST:$PORT"
    log "Docs:   http://$HOST:$PORT/docs"
    log "Health: http://$HOST:$PORT/health"
    log "Model:  $MODEL via $OLLAMA_HOST"
    printf '\n'
}

# --------------------------------------------------------------------------- #
# Background-process toggle (default)
# --------------------------------------------------------------------------- #

# The stored PID is only meaningful if it still identifies our uvicorn process.
# PIDs get recycled, so check the command line as well.
bg_process_alive() {
    [ -f "$PID_FILE" ] || return 1
    local pid cmd
    pid="$(cat "$PID_FILE" 2>/dev/null || true)"
    [[ "$pid" =~ ^[0-9]+$ ]] || return 1
    kill -0 "$pid" 2>/dev/null || return 1

    if [ -r "/proc/$pid/cmdline" ]; then
        cmd="$(tr '\0' ' ' < "/proc/$pid/cmdline" 2>/dev/null || true)"
    elif command -v ps >/dev/null 2>&1; then
        cmd="$(ps -p "$pid" -o args= 2>/dev/null || true)"
    else
        cmd="unknown"
    fi
    if [ "$cmd" != "unknown" ]; then
        [[ "$cmd" == *uvicorn* && "$cmd" == *app.main:app* ]] || return 1
    fi
    return 0
}

# Healthy = our process is alive AND the port actually answers.
bg_running() {
    bg_process_alive && api_responding
}

bg_start() {
    if bg_running; then
        log "API is already running (PID $(cat "$PID_FILE"))"
        return 0
    fi
    if bg_process_alive; then
        warn "Stored process is alive but not answering on port $PORT - stopping it first"
        bg_stop
    elif [ -f "$PID_FILE" ]; then
        warn "Removing stale PID file (PID $(cat "$PID_FILE"))"
        rm -f "$PID_FILE"
    fi
    mkdir -p "$LOG_DIR"
    if api_responding; then
        warn "Port $PORT already answers /health; check for another server"
    fi
    cd "$SCRIPT_DIR"
    local pid ready
    nohup "$VENV_DIR/bin/python" -m uvicorn app.main:app --host "$HOST" --port "$PORT" \
        >"$LOG_FILE" 2>&1 &
    pid="$!"
    echo "$pid" > "$PID_FILE"
    log "Started API (PID $pid), log: $LOG_FILE"

    ready=0
    for _ in $(seq 1 40); do
        if ! kill -0 "$pid" 2>/dev/null; then
            warn "uvicorn exited during startup. Last log lines:"
            tail -n 20 "$LOG_FILE" >&2 || true
            rm -f "$PID_FILE"
            die "Startup failed"
        fi
        if api_responding; then ready=1; break; fi
        sleep 0.5
    done
    if [ "$ready" -eq 1 ]; then
        log "Health check passed"
        print_urls
    else
        warn "No response yet; check: tail -n 50 $LOG_FILE"
    fi
}

bg_stop() {
    if ! bg_process_alive; then
        rm -f "$PID_FILE"
        log "API is not running"
        return 0
    fi
    local pid
    pid="$(cat "$PID_FILE")"
    kill "$pid" 2>/dev/null || true
    for _ in $(seq 1 10); do
        kill -0 "$pid" 2>/dev/null || break
        sleep 0.3
    done
    if kill -0 "$pid" 2>/dev/null; then
        warn "Process $pid did not exit; sending SIGKILL"
        kill -9 "$pid" 2>/dev/null || true
    fi
    rm -f "$PID_FILE"
    log "Stopped API (PID $pid)"
}

# --------------------------------------------------------------------------- #
# systemd --user toggle
# --------------------------------------------------------------------------- #

service_active() {
    command -v systemctl >/dev/null 2>&1 && systemctl --user is-active --quiet "$UNIT_NAME"
}

install_unit() {
    command -v systemctl >/dev/null 2>&1 || die "systemctl is required for --service"
    local unit_dir="${XDG_CONFIG_HOME:-$HOME/.config}/systemd/user"
    mkdir -p "$unit_dir"
    cat > "$unit_dir/$UNIT_NAME" <<EOF
[Unit]
Description=Local PDF Redactor API
After=network.target

[Service]
Type=simple
WorkingDirectory=$SCRIPT_DIR
EnvironmentFile=$SCRIPT_DIR/.env
ExecStart=$VENV_DIR/bin/python -m uvicorn app.main:app --host $HOST --port $PORT
Restart=on-failure
RestartSec=3

[Install]
WantedBy=default.target
EOF
    systemctl --user daemon-reload
    systemctl --user enable "$UNIT_NAME" >/dev/null 2>&1 || true
}

toggle_service() {
    prepare
    install_unit
    if service_active; then
        systemctl --user stop "$UNIT_NAME"
        log "Stopped systemd service $UNIT_NAME"
    else
        systemctl --user start "$UNIT_NAME"
        log "Started systemd service $UNIT_NAME"
        print_urls
        log "Status: systemctl --user status $UNIT_NAME"
        log "Tip:    loginctl enable-linger $USER  # keep it running after logout"
    fi
}

# --------------------------------------------------------------------------- #
# Docker toggle
# --------------------------------------------------------------------------- #

docker_exists() {
    command -v docker >/dev/null 2>&1 || return 1
    docker container inspect pdf-redactor >/dev/null 2>&1
}

docker_running() {
    docker_exists || return 1
    [ "$(docker inspect -f '{{.State.Running}}' pdf-redactor 2>/dev/null)" = "true" ]
}

toggle_docker() {
    command -v docker >/dev/null 2>&1 || die "docker is required for --docker"
    if docker_exists; then
        if docker_running; then
            docker stop pdf-redactor >/dev/null
            log "Stopped Docker container pdf-redactor"
        else
            docker start pdf-redactor >/dev/null
            log "Started Docker container pdf-redactor"
            print_urls
        fi
        return 0
    fi
    ensure_env_file
    log "Building image pdf-redactor"
    docker build -t pdf-redactor "$SCRIPT_DIR"
    docker run -d --name pdf-redactor --restart unless-stopped \
        -p "$HOST:$PORT:8000" \
        --add-host=host.docker.internal:host-gateway \
        -e "OLLAMA_HOST=${OLLAMA_HOST/http:\/\/localhost/http:\/\/host.docker.internal}" \
        -e "OLLAMA_MODEL=$MODEL" \
        pdf-redactor >/dev/null
    log "Started Docker container pdf-redactor"
    log "On Linux, Ollama must listen on 0.0.0.0:11434 for the container to reach it"
    print_urls
}

# --------------------------------------------------------------------------- #
# Status / logs
# --------------------------------------------------------------------------- #

show_status() {
    log "PID file:   $( [ -f "$PID_FILE" ] && cat "$PID_FILE" || echo none )"
    if bg_running; then
        log "Background: RUNNING (process + HTTP OK)"
    elif bg_process_alive; then
        log "Background: STALE (process alive, port $PORT not answering)"
    elif [ -f "$PID_FILE" ]; then
        log "Background: STALE PID file - next toggle will clean it up"
    else
        log "Background: stopped"
    fi
    if service_active; then log "systemd:    RUNNING ($UNIT_NAME)"; else log "systemd:    stopped"; fi
    if docker_running; then log "Docker:     RUNNING (pdf-redactor)"; else log "Docker:     stopped"; fi
    if api_responding; then log "HTTP:       responding on port $PORT"; else log "HTTP:       no response on port $PORT"; fi
}

show_logs() {
    if [ -f "$LOG_FILE" ]; then
        tail -n 50 "$LOG_FILE"
    else
        warn "No log file yet: $LOG_FILE"
    fi
    if service_active; then
        log "systemd logs: journalctl --user -u $UNIT_NAME -n 50"
    fi
    if docker_exists; then
        log "Docker logs:  docker logs -n 50 pdf-redactor"
    fi
}

# --------------------------------------------------------------------------- #
# Dispatch
# --------------------------------------------------------------------------- #

case "$ACTION" in
    toggle)
        if bg_running; then bg_stop; else prepare; bg_start; fi
        ;;
    start)
        prepare
        bg_start
        ;;
    stop)
        bg_stop
        ;;
    restart)
        bg_stop
        prepare
        bg_start
        ;;
    foreground)
        prepare
        print_urls
        log "Running in foreground - Ctrl-C to stop"
        exec "$VENV_DIR/bin/python" -m uvicorn app.main:app --host "$HOST" --port "$PORT"
        ;;
    service)
        toggle_service
        ;;
    docker)
        toggle_docker
        ;;
    status)
        show_status
        ;;
    logs)
        show_logs
        ;;
    check)
        check_prerequisites
        ensure_env_file
        ensure_ollama
        [ -x "$VENV_DIR/bin/python" ] && log "Virtualenv present: $VENV_DIR" || warn "Virtualenv missing - run ./deploy.sh first"
        print_urls
        ;;
esac
