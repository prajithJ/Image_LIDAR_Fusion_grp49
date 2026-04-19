#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
AUTHORIZED_KEYS="$ROOT_DIR/.remote/authorized_keys"

mkdir -p "$(dirname "$AUTHORIZED_KEYS")"
touch "$AUTHORIZED_KEYS"
chmod 600 "$AUTHORIZED_KEYS"

if [[ $# -ne 1 ]]; then
  echo "Usage:"
  echo "  $0 /path/to/id_ed25519.pub"
  echo "  $0 'ssh-ed25519 AAAAC3... user@host'"
  exit 1
fi

if [[ -f "$1" ]]; then
  KEY_CONTENT="$(cat "$1")"
else
  KEY_CONTENT="$1"
fi

if grep -qxF "$KEY_CONTENT" "$AUTHORIZED_KEYS"; then
  echo "Key already present"
  exit 0
fi

printf '%s\n' "$KEY_CONTENT" >>"$AUTHORIZED_KEYS"
echo "Added key to $AUTHORIZED_KEYS"
