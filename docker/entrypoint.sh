#!/bin/sh
# Make sure a retrieval index exists (copy the bundled demo pack on first start),
# then run the service command.
set -e
python - <<'PY'
from app.demo import index_ready, load_demo_data
if not index_ready():
    print("[entrypoint] no index found:", load_demo_data())
else:
    print("[entrypoint] index ready")
PY
exec "$@"
