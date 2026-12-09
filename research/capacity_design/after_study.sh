#!/bin/bash
# Wait for a specified deployment-independent training or evaluation job.
set -eo pipefail
status=$1
shift
while [[ ! -s "$status" ]]; do sleep 10; done
test "$(cat "$status")" = 0
exec "$@"
