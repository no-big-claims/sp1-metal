//go:build unix

package prooflock

import (
	"errors"
	"os"
	"os/exec"
	"syscall"
	"testing"
)

func TestLockAcrossProcesses(t *testing.T) {
	const env = "SP1_TEST_PROOF_LOCK"
	if address := os.Getenv(env); address != "" {
		lock, err := acquire(address)
		if os.Getenv("SP1_TEST_EXPECT_BUSY") != "" {
			if !errors.Is(err, syscall.EADDRINUSE) {
				t.Fatalf("expected contention, got %v", err)
			}
		} else if err != nil {
			t.Fatal(err)
		}
		_ = lock // This process exits while holding the socket.
		return
	}
	lock, err := acquire("127.0.0.1:0")
	if err != nil {
		t.Fatal(err)
	}
	address := lock.LocalAddr().String()
	child := func(busy bool) {
		cmd := exec.Command(os.Args[0], "-test.run=^TestLockAcrossProcesses$")
		cmd.Env = append(os.Environ(), env+"="+address)
		if busy {
			cmd.Env = append(cmd.Env, "SP1_TEST_EXPECT_BUSY=1")
		}
		if out, err := cmd.CombinedOutput(); err != nil {
			t.Fatalf("%v: %s", err, out)
		}
	}
	child(true)
	if err = lock.Close(); err != nil {
		t.Fatal(err)
	}
	child(false)
	next, err := acquire(address)
	if err != nil {
		t.Fatal(err)
	}
	next.Close()
}
