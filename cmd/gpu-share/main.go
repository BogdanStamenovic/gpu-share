// gpu-share: one front door for the GPU. It sits on ollama's port, decides
// who gets the 8 GB card, and routes chosen models to the turbo3 llama.cpp fork.
package main

import (
	"bytes"
	"context"
	"encoding/json"
	"flag"
	"fmt"
	"io"
	"log"
	"net/http"
	"os"
	"os/exec"
	"os/signal"
	"path/filepath"
	"strings"
	"syscall"
	"time"

	"github.com/BogdanStamenovic/gpu-share/internal/broker"
)

const usage = `gpu-share - GPU admission front door for ollama, the turbo3 llama-server and cvoiced

usage:
  gpu-share serve                 run the broker (normally via the gpu-share user unit)
  gpu-share status                what holds VRAM, live calls, recent evictions
  gpu-share plan MODEL            dry run: what loading MODEL would evict, without doing it
  gpu-share args MODEL            the llama-server command line a routed MODEL would get
  gpu-share call begin [ID]       reserve the call budget (prints the lease)
  gpu-share call renew LEASE
  gpu-share call end LEASE
  gpu-share config                print the effective config as JSON
  gpu-share run [opts] -- CMD...  run CMD under a GPU lease bound to it; released when it exits
      --mib N        VRAM estimate (required; the broker learns the real peak per --name)
      --class C      interactive | llm | batch (default batch)
      --name X       lease name (default: CMD's basename)
      --wait S       seconds to wait for room (default: broker's, 120)
      --reclaim R    park (default) | stop | none: how the broker may take the room back
      --reloadable   CMD is a server cheap to restart: idle (not marked busy) it yields to any load
      --cpu-ok       if refused, run CMD anyway with CUDA_VISIBLE_DEVICES= and GPU_SHARE_DENIED=1
  gpu-share lease acquire --name X --mib N [--class C] [--pid P] [--reclaim R]
                  [--yield-url U] [--stop-cmd S] [--unit U] [--wait S]
  gpu-share lease renew|release LEASE
  gpu-share lease busy|idle LEASE          mark a reloadable lease's server busy or done

flags (before the command):
  -config PATH   default ~/.config/gpu-share/config.json (missing file = built-in defaults)
  -url URL       broker to talk to for client commands (default from config listen)

exit codes: 0 ok, 1 runtime failure, 2 usage error, 75 no GPU room within --wait
(run: otherwise CMD's own exit code)
`

func main() {
	home, _ := os.UserHomeDir()
	cfgPath := flag.String("config", filepath.Join(home, ".config/gpu-share/config.json"), "")
	urlFlag := flag.String("url", "", "")
	flag.Usage = func() { fmt.Fprint(os.Stderr, usage) }
	flag.Parse()
	args := flag.Args()
	if len(args) == 0 {
		fmt.Fprint(os.Stderr, usage)
		os.Exit(2)
	}
	cfg, err := broker.Load(*cfgPath)
	if err != nil {
		fmt.Fprintln(os.Stderr, "gpu-share:", err)
		os.Exit(2)
	}
	base := *urlFlag
	if base == "" {
		hp := cfg.Listen
		if strings.HasPrefix(hp, "0.0.0.0:") {
			hp = "127.0.0.1:" + strings.TrimPrefix(hp, "0.0.0.0:")
		}
		base = "http://" + hp
	}

	switch args[0] {
	case "serve":
		os.Exit(serve(cfg))
	case "status":
		os.Exit(client("GET", base+"/gpu-share/status", nil))
	case "plan":
		if len(args) != 2 {
			die2("plan needs MODEL")
		}
		os.Exit(client("GET", base+"/gpu-share/plan?model="+args[1], nil))
	case "args":
		if len(args) != 2 {
			die2("args needs MODEL")
		}
		prof, ok := cfg.Models[args[1]]
		if !ok {
			fmt.Fprintf(os.Stderr, "%s is not routed to llama-server; it goes to ollama\n", args[1])
			os.Exit(1)
		}
		b := broker.New(cfg)
		a, err := b.Turbo.Args(prof, cfg.Profiles[prof], []string{args[1]})
		if err != nil {
			fmt.Fprintln(os.Stderr, "gpu-share:", err)
			os.Exit(1)
		}
		bin := cfg.LlamaServer
		if p := cfg.Profiles[prof]; p.LlamaServer != "" {
			bin = p.LlamaServer
		}
		fmt.Println(bin + " " + strings.Join(a, " "))
	case "call":
		if len(args) < 2 {
			die2("call begin|renew|end")
		}
		v := map[string]string{}
		switch args[1] {
		case "begin":
			if len(args) > 2 {
				v["id"] = args[2]
			}
		case "renew", "end":
			if len(args) != 3 {
				die2("call " + args[1] + " needs LEASE")
			}
			v["lease"] = args[2]
		default:
			die2("call begin|renew|end")
		}
		body, _ := json.Marshal(v)
		os.Exit(client("POST", base+"/gpu-share/call/"+args[1], body))
	case "config":
		out, _ := json.MarshalIndent(cfg, "", "  ")
		fmt.Println(string(out))
	case "run":
		os.Exit(run(base, args[1:]))
	case "lease":
		os.Exit(leaseCmd(base, args[1:]))
	default:
		die2("unknown command " + args[0])
	}
}

func die2(msg string) {
	fmt.Fprintln(os.Stderr, "gpu-share:", msg)
	fmt.Fprint(os.Stderr, usage)
	os.Exit(2)
}

func client(method, url string, body []byte) int {
	req, _ := http.NewRequest(method, url, bytes.NewReader(body))
	req.Header.Set("Content-Type", "application/json")
	resp, err := (&http.Client{Timeout: 30 * time.Second}).Do(req)
	if err != nil {
		fmt.Fprintln(os.Stderr, "gpu-share: broker not reachable:", err)
		return 1
	}
	defer resp.Body.Close()
	b, _ := io.ReadAll(resp.Body)
	var pretty bytes.Buffer
	if json.Indent(&pretty, b, "", "  ") == nil {
		b = pretty.Bytes()
	}
	fmt.Println(string(b))
	if resp.StatusCode/100 != 2 {
		return 1
	}
	return 0
}

func serve(cfg broker.Config) int {
	b := broker.New(cfg)
	s, err := broker.NewServer(b)
	if err != nil {
		log.Print(err)
		return 1
	}
	ctx, stop := signal.NotifyContext(context.Background(), syscall.SIGTERM, syscall.SIGINT)
	defer stop()
	b.Startup(ctx)
	go b.Reconcile(ctx)
	srv := &http.Server{Addr: cfg.Listen, Handler: s}
	go func() {
		<-ctx.Done()
		sctx, cancel := context.WithTimeout(context.Background(), 10*time.Second)
		defer cancel()
		srv.Shutdown(sctx)
	}()
	log.Printf("gpu-share: listening on %s, ollama at %s, llama-server port %d", cfg.Listen, cfg.Ollama, cfg.TurboPort)
	err = srv.ListenAndServe()
	rctx, rcancel := context.WithTimeout(context.Background(), 60*time.Second)
	b.ResumeOnShutdown(rctx)
	rcancel()
	b.Turbo.Stop()
	if err != nil && err != http.ErrServerClosed {
		log.Print(err)
		return 1
	}
	return 0
}

type leaseFlags struct {
	req   broker.LeaseReq
	cpuOK bool
	fs    *flag.FlagSet
}

func newLeaseFlags(name string) *leaseFlags {
	lf := &leaseFlags{fs: flag.NewFlagSet(name, flag.ContinueOnError)}
	lf.fs.Usage = func() { fmt.Fprint(os.Stderr, usage) }
	lf.fs.IntVar(&lf.req.MiB, "mib", 0, "")
	lf.fs.StringVar(&lf.req.Class, "class", "batch", "")
	lf.fs.StringVar(&lf.req.Name, "name", "", "")
	lf.fs.IntVar(&lf.req.WaitS, "wait", 0, "")
	lf.fs.StringVar(&lf.req.Reclaim, "reclaim", "", "")
	lf.fs.BoolVar(&lf.req.Reloadable, "reloadable", false, "")
	return lf
}

// postLease asks for room. The HTTP timeout sits above the wait, which the
// broker enforces.
func postLease(base string, req broker.LeaseReq) (broker.LeaseGrant, int, string, error) {
	body, _ := json.Marshal(req)
	wait := req.WaitS
	if wait <= 0 {
		wait = 3600
	}
	hc := &http.Client{Timeout: time.Duration(wait+30) * time.Second}
	resp, err := hc.Post(base+"/gpu-share/lease", "application/json", bytes.NewReader(body))
	if err != nil {
		return broker.LeaseGrant{}, 0, "", err
	}
	defer resp.Body.Close()
	data, _ := io.ReadAll(resp.Body)
	var g broker.LeaseGrant
	if resp.StatusCode == 200 {
		err = json.Unmarshal(data, &g)
		return g, 200, "", err
	}
	var e struct {
		Error  string `json:"error"`
		Reason string `json:"reason"`
	}
	json.Unmarshal(data, &e)
	msg := e.Reason
	if msg == "" {
		msg = e.Error
	}
	return g, resp.StatusCode, msg, nil
}

func release(base, id string) {
	body, _ := json.Marshal(map[string]string{"lease": id})
	hc := &http.Client{Timeout: 5 * time.Second}
	if resp, err := hc.Post(base+"/gpu-share/lease/release", "application/json", bytes.NewReader(body)); err == nil {
		resp.Body.Close()
	}
}

func run(base string, argv []string) int {
	lf := newLeaseFlags("run")
	lf.fs.BoolVar(&lf.cpuOK, "cpu-ok", false, "")
	if err := lf.fs.Parse(argv); err != nil {
		return 2
	}
	cmdv := lf.fs.Args()
	if len(cmdv) == 0 {
		die2("run needs -- CMD")
	}
	if lf.req.MiB <= 0 {
		die2("run needs --mib (a VRAM estimate)")
	}
	if lf.req.Name == "" {
		lf.req.Name = filepath.Base(cmdv[0])
	}
	// The lease is bound to this wrapper's pid: the broker attributes the
	// child tree's VRAM to it, and a kill -9 of the wrapper ends the lease.
	lf.req.PID = os.Getpid()
	env := os.Environ()
	lease := ""
	if os.Getenv("GPU_SHARE_LEASE") != "" {
		// Already inside a lease (a leased script calling another): do not
		// ask twice for the same memory.
	} else {
		g, code, why, err := postLease(base, lf.req)
		switch {
		case err != nil:
			fmt.Fprintf(os.Stderr, "gpu-share run: broker not reachable (%v); running %s unmanaged\n", err, lf.req.Name)
		case code == 200:
			lease = g.ID
			env = append(env, "GPU_SHARE_LEASE="+g.ID)
		case code == 503 && lf.cpuOK:
			fmt.Fprintf(os.Stderr, "gpu-share run: no GPU room (%s); running %s on the CPU\n", why, lf.req.Name)
			env = append(env, "CUDA_VISIBLE_DEVICES=", "GPU_SHARE_DENIED=1")
		case code == 503:
			fmt.Fprintf(os.Stderr, "gpu-share run: no GPU room within the wait: %s\n", why)
			return 75
		default:
			fmt.Fprintf(os.Stderr, "gpu-share run: lease refused (HTTP %d): %s\n", code, why)
			return 2
		}
	}
	c := exec.Command(cmdv[0], cmdv[1:]...)
	c.Stdin, c.Stdout, c.Stderr, c.Env = os.Stdin, os.Stdout, os.Stderr, env
	if err := c.Start(); err != nil {
		if lease != "" {
			release(base, lease)
		}
		fmt.Fprintln(os.Stderr, "gpu-share run:", err)
		return 127
	}
	sigs := make(chan os.Signal, 4)
	signal.Notify(sigs, syscall.SIGINT, syscall.SIGTERM, syscall.SIGHUP)
	go func() {
		for s := range sigs {
			c.Process.Signal(s)
		}
	}()
	err := c.Wait()
	signal.Stop(sigs)
	if lease != "" {
		release(base, lease)
	}
	if ee, ok := err.(*exec.ExitError); ok {
		if ws, ok := ee.Sys().(syscall.WaitStatus); ok && ws.Signaled() {
			return 128 + int(ws.Signal())
		}
		return ee.ExitCode()
	}
	if err != nil {
		fmt.Fprintln(os.Stderr, "gpu-share run:", err)
		return 1
	}
	return 0
}

func leaseCmd(base string, argv []string) int {
	if len(argv) == 0 {
		die2("lease acquire|renew|release")
	}
	switch argv[0] {
	case "renew", "release":
		if len(argv) != 2 {
			die2("lease " + argv[0] + " needs LEASE")
		}
		body, _ := json.Marshal(map[string]string{"lease": argv[1]})
		return client("POST", base+"/gpu-share/lease/"+argv[0], body)
	case "busy", "idle":
		if len(argv) != 2 {
			die2("lease " + argv[0] + " needs LEASE")
		}
		body, _ := json.Marshal(map[string]any{"lease": argv[1], "busy": argv[0] == "busy"})
		return client("POST", base+"/gpu-share/lease/busy", body)
	case "acquire":
		lf := newLeaseFlags("lease acquire")
		lf.fs.IntVar(&lf.req.PID, "pid", 0, "")
		lf.fs.StringVar(&lf.req.YieldURL, "yield-url", "", "")
		lf.fs.StringVar(&lf.req.StopCmd, "stop-cmd", "", "")
		lf.fs.StringVar(&lf.req.Unit, "unit", "", "")
		if err := lf.fs.Parse(argv[1:]); err != nil {
			return 2
		}
		g, code, why, err := postLease(base, lf.req)
		switch {
		case err != nil:
			fmt.Fprintln(os.Stderr, "gpu-share: broker not reachable:", err)
			return 1
		case code == 503:
			fmt.Fprintln(os.Stderr, "gpu-share: no GPU room within the wait:", why)
			return 75
		case code != 200:
			fmt.Fprintf(os.Stderr, "gpu-share: lease refused (HTTP %d): %s\n", code, why)
			return 2
		}
		out, _ := json.MarshalIndent(g, "", "  ")
		fmt.Println(string(out))
		return 0
	}
	die2("lease acquire|renew|release")
	return 2
}
