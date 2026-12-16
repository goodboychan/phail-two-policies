#!/bin/bash
# Entrypoint of the hybrid image (serving-v33): the pi0.5 DROID joint-position server on the loopback, now
# pi05_batched.py (serving-v33) in place of openpi's serve_policy.py, so RoboLab sessions that ask at once are answered
# in one batch of up to PI05_MAX_BATCH (4; every padded size compiles before its port opens); then MolmoBot's server,
# which waits for it (MOLMOBOT_PI05_WS) before warming up and binding :8000, and sends it the episodes
# MOLMOBOT_PI05_ROUTE names. The pi0.5 process logs with a [pi05] prefix into the container's log. When MolmoBot's
# server exits, the container ends with it.
set -u
# openpi's serve_policy.py resolves the container's hostname for a log line and dies when it cannot (a container
# with no network); make the name resolve to the loopback when it does not.
getent hosts "$(hostname)" >/dev/null 2>&1 || echo "127.0.0.1 $(hostname)" >> /etc/hosts 2>/dev/null || true
(
  cd /openpi || exit 1
  PYTHONPATH=/openpi/src:/openpi/packages/openpi-client/src \
  OPENPI_DATA_HOME=/opt/positronic/openpi-data HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
  XLA_PYTHON_CLIENT_PREALLOCATE=false \
  exec /.venv/bin/python /opt/molmobot-serving/pi05_batched.py --port "${PI05_PORT:-8011}" \
    --config pi05_droid_jointpos --dir /opt/positronic/checkpoints/pi05_droid_jointpos/0
) 2>&1 | sed -u 's/^/[pi05] /' &
cd /
exec /opt/molmobot-venv/bin/python -m molmobot_serving.server "$@"
