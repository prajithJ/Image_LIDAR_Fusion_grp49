#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
REMOTE_DIR="$ROOT_DIR/.remote"
HOST_KEY="$REMOTE_DIR/ssh_host_ed25519_key"
AUTHORIZED_KEYS="$REMOTE_DIR/authorized_keys"
CONFIG_FILE="$REMOTE_DIR/sshd_config"
PID_FILE="$REMOTE_DIR/sshd.pid"
LOG_FILE="$REMOTE_DIR/sshd.log"
PORT="${1:-2222}"
USERNAME="${USER:-boss}"

mkdir -p "$REMOTE_DIR"
touch "$AUTHORIZED_KEYS"
chmod 600 "$AUTHORIZED_KEYS"

if [[ ! -f "$HOST_KEY" ]]; then
  ssh-keygen -t ed25519 -N "" -f "$HOST_KEY" >/dev/null
fi

if [[ -f "$HOME/.ssh/id_ed25519.pub" ]] && ! grep -qxF "$(cat "$HOME/.ssh/id_ed25519.pub")" "$AUTHORIZED_KEYS"; then
  cat "$HOME/.ssh/id_ed25519.pub" >>"$AUTHORIZED_KEYS"
fi

cat >"$CONFIG_FILE" <<EOF
Port $PORT
ListenAddress 0.0.0.0
Protocol 2
HostKey $HOST_KEY
PidFile $PID_FILE
AuthorizedKeysFile $AUTHORIZED_KEYS
PasswordAuthentication no
KbdInteractiveAuthentication no
ChallengeResponseAuthentication no
UsePAM no
PermitRootLogin no
PubkeyAuthentication yes
PermitEmptyPasswords no
AllowUsers $USERNAME
X11Forwarding no
AllowTcpForwarding yes
PrintMotd no
Subsystem sftp internal-sftp
EOF

if [[ -f "$PID_FILE" ]] && kill -0 "$(cat "$PID_FILE")" 2>/dev/null; then
  echo "Remote SSHD already running on port $PORT"
  exit 0
fi

rm -f "$PID_FILE"
/usr/sbin/sshd -f "$CONFIG_FILE" -E "$LOG_FILE"
echo "Remote SSHD started"
echo "Config: $CONFIG_FILE"
echo "PID file: $PID_FILE"
echo "Authorized keys: $AUTHORIZED_KEYS"
echo "Log: $LOG_FILE"
echo "Port: $PORT"
