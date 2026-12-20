package broker

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"os/exec"
	"strconv"
	"strings"
	"time"
)

// ParkRec is the subset of a seethis record the broker reads.
type ParkRec struct {
	ID         string  `json:"id"`
	PID        int     `json:"pid"`
	Unit       string  `json:"unit"`
	Mode       string  `json:"mode"`  // "ram" (park) or "disk" (hibernate)
	State      string  `json:"state"` // "parked", "hibernated", "resumed"
	VRAMMiB    int     `json:"vram_mib"`
	ImageBytes int64   `json:"image_bytes"`
	OutMS      int     `json:"out_ms"`
	BackMS     int     `json:"back_ms"`
	ParkedPIDs []int   `json:"parked_pids"`
	At         float64 `json:"at"`
	Warning    string  `json:"warning"`
}

// Seethis is the freezer. An interface so the policy is testable without a
// GPU, CRIU or sudo.
type Seethis interface {
	// Park moves pid's GPU state to RAM (disk=false) or writes its whole tree
	// to disk (disk=true). unit, when set, is used instead of pid.
	Park(ctx context.Context, pid int, unit string, disk bool) (ParkRec, error)
	Resume(ctx context.Context, id string) (ParkRec, error)
	// Live lists records still parked or hibernated.
	Live(ctx context.Context) ([]ParkRec, error)
}

// SeethisCLI runs manager-27's seethis. Its exit codes: 0 ok, 1 failed, 2 usage.
type SeethisCLI struct {
	Bin      string
	TimeoutS int // seethis park --timeout: how long the CUDA lock waits for in-flight work
}

func (s SeethisCLI) run(ctx context.Context, timeout time.Duration, args ...string) ([]byte, error) {
	ctx, cancel := context.WithTimeout(ctx, timeout)
	defer cancel()
	// --json must come before the verb.
	cmd := exec.CommandContext(ctx, s.Bin, append([]string{"--json"}, args...)...)
	var stderr bytes.Buffer
	cmd.Stderr = &stderr
	out, err := cmd.Output()
	if err != nil {
		msg := strings.TrimSpace(stderr.String())
		if len(msg) > 400 {
			msg = msg[len(msg)-400:]
		}
		return out, fmt.Errorf("seethis %s: %v: %s", strings.Join(args, " "), err, msg)
	}
	return out, nil
}

func (s SeethisCLI) Park(ctx context.Context, pid int, unit string, disk bool) (ParkRec, error) {
	verb := "park"
	if disk {
		verb = "hibernate"
	}
	args := []string{verb}
	if unit != "" {
		args = append(args, "--unit", unit)
	} else {
		args = append(args, strconv.Itoa(pid))
	}
	if !disk && s.TimeoutS > 0 {
		args = append(args, "--timeout", strconv.Itoa(s.TimeoutS))
	}
	out, err := s.run(ctx, time.Duration(s.TimeoutS+60)*time.Second, args...)
	var r ParkRec
	if err != nil {
		return r, err
	}
	return r, json.Unmarshal(out, &r)
}

func (s SeethisCLI) Resume(ctx context.Context, id string) (ParkRec, error) {
	out, err := s.run(ctx, 120*time.Second, "resume", id)
	var r ParkRec
	if err != nil {
		return r, err
	}
	return r, json.Unmarshal(out, &r)
}

func (s SeethisCLI) Live(ctx context.Context) ([]ParkRec, error) {
	out, err := s.run(ctx, 30*time.Second, "status")
	var rs []ParkRec
	if err != nil {
		return nil, err
	}
	return rs, json.Unmarshal(out, &rs)
}
