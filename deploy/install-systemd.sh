#!/usr/bin/env bash
# Install ChaoXi Foundry (潮汐·铸模) as a systemd service.
#
#   sudo ./deploy/install-systemd.sh
#   sudo SERVICE_USER=jev ./deploy/install-systemd.sh
#   sudo SKIP_START=1 ./deploy/install-systemd.sh
#
# The repository must already be set up (./deploy.sh setup) and the service
# user must be able to read/write backend/ and its data directories.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
APP_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
TEMPLATE="$SCRIPT_DIR/systemd/chaoxi-foundry.service"
TARGET="/etc/systemd/system/chaoxi-foundry.service"

if [ "$(id -u)" -ne 0 ]; then
  echo "Run as root: sudo $0" >&2
  exit 1
fi

if [ ! -x "$APP_DIR/backend/.venv/bin/uvicorn" ]; then
  echo "Backend venv missing. Run ./deploy.sh setup first." >&2
  exit 1
fi

SERVICE_USER="${SERVICE_USER:-${SUDO_USER:-root}}"
if ! id "$SERVICE_USER" >/dev/null 2>&1; then
  echo "Unknown service user: $SERVICE_USER" >&2
  exit 1
fi
SERVICE_GROUP="$(id -gn "$SERVICE_USER")"

if ! id -nG "$SERVICE_USER" | tr ' ' '\n' | grep -qx "$(stat -c '%G' "$APP_DIR")"; then
  echo "Warning: $SERVICE_USER may not have write access to $APP_DIR." >&2
  echo "         Data directories are created by ./deploy.sh setup/start." >&2
fi

install -d -m 0755 /etc/systemd/system
sed \
  -e "s#__APP_DIR__#$APP_DIR#g" \
  -e "s#__SERVICE_USER__#$SERVICE_USER#g" \
  -e "s#__SERVICE_GROUP__#$SERVICE_GROUP#g" \
  "$TEMPLATE" >"$TARGET"
chmod 0644 "$TARGET"

systemctl daemon-reload
systemctl enable chaoxi-foundry.service

if [ "${SKIP_START:-0}" != "1" ]; then
  systemctl restart chaoxi-foundry.service
  sleep 2
  systemctl --no-pager --full status chaoxi-foundry.service || true
fi

echo
echo "Installed $TARGET"
echo "User/group: $SERVICE_USER:$SERVICE_GROUP"
echo "Logs: journalctl -u chaoxi-foundry -f"
echo "Config: $APP_DIR/backend/.env, optional /etc/chaoxi-foundry.env"
