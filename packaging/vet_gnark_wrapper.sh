#!/usr/bin/env bash
# Vet and test the portable wrapper against its pinned Go modules.
set -euo pipefail
root=$(cd "$(dirname "$0")/../verification/gnark-metal" && pwd -P)
stage=$(mktemp -d)
trap 'rm -rf "$stage"' EXIT
cd "$stage"
mkdir cmd
cp "$root/cmd_main.go" cmd/main.go
cp "$root/cmd_main_test.go" cmd/main_test.go
cp -R "$root/sp1" "$root/prooflock" .
cp "$root"/{go.mod,go.sum} .
go mod edit -dropreplace github.com/consensys/gnark-crypto
go vet ./...

go test -count=1 ./...
