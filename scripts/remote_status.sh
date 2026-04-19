#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
REMOTE_DIR="$ROOT_DIR/.remote"
PID_FILE="$REMOTE_DIR/sshd.pid"
CONFIG_FILE="$REMOTE_DIR/sshd_config"
LOG_FILE="$REMOTE_DIR/sshd.log"

if [[ -f "$PID_FILE" ]] && kill -0 "$(cat "$PID_FILE")" 2>/dev/null; then
  echo "status=running"
  echo "pid=$(cat "$PID_FILE")"
else
  echo "status=stopped"
fi

if [[ -f "$CONFIG_FILE" ]]; then
  echo "config=$CONFIG_FILE"
  awk '/^Port /{print "port="$2} /^AuthorizedKeysFile /{print "authorized_keys="$2}' "$CONFIG_FILE"
fi

if [[ -f "$LOG_FILE" ]]; then
  echo "log=$LOG_FILE"
  tail -n 20 "$LOG_FILE"
fi
