#!/usr/bin/env bash
set -euo pipefail
out="$1"
shift
tools=$(cd "$(dirname "$0")" && pwd -P)
export PATH="$tools:$PATH"
module=$(go list -m -f '{{.Dir}}' github.com/consensys/gnark-crypto)
SP1_GNARK_CRYPTO_SRC=$(cd "$module" && pwd -P)
export SP1_GNARK_CRYPTO_SRC
export SP1_GNARK_CRYPTO_LOGICAL="$module"
CGO_ENABLED=1 GOARCH=arm64 go build -a -trimpath -buildvcs=false \
  -toolexec=sp1-metal-go-tool -ldflags='-s -w -buildid= -extldflags=-Wl,-no_uuid' "$@" -o "$out" ./cmd/
