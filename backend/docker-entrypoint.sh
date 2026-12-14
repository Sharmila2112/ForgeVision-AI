#!/bin/sh
# Apply database migrations, then hand control to the server command (uvicorn by default).
set -eu
echo "applying database migrations"
alembic upgrade head
exec "$@"
