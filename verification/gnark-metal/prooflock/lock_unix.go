//go:build unix

// Package prooflock serializes native proving across local OS accounts.
package prooflock

import (
	"errors"
	"fmt"
	"net"
	"syscall"
)

// A loopback-only UDP bind is exclusive across users and released by the kernel
// on exit. The helper never sends or receives data on this socket.
const proofLockAddress = "127.0.0.1:39761"

func Acquire() (net.PacketConn, error) {
	return acquire(proofLockAddress)
}

func acquire(address string) (net.PacketConn, error) {
	socket, err := net.ListenPacket("udp4", address)
	if errors.Is(err, syscall.EADDRINUSE) {
		return nil, fmt.Errorf("native proving lock is busy: %w", err)
	}
	return socket, err
}
