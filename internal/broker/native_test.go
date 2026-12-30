package broker

import (
	"encoding/json"
	"io"
	"net/http"
	"net/http/httptest"
	"net/url"
	"os"
	"os/exec"
	"path/filepath"
	"slices"
	"strconv"
	"strings"
	"testing"
	"time"
)

// ggufServer: a broker with one bare-GGUF model whose llama-server is faked by h
// and already "running", so no process starts and no GPU is touched.
func ggufServer(t *testing.T, h http.HandlerFunc) *Server {
	t.Helper()
	b := testBroker(t, newFake(map[int]int{}), t.TempDir(), &clock{t: time.Now()})
	gguf := filepath.Join(t.TempDir(), "m-00001-of-00002.gguf")
	os.WriteFile(gguf, make([]byte, 10), 0o644)
	os.WriteFile(strings.Replace(gguf, "00001-of", "00002-of", 1), make([]byte, 5), 0o644)
	b.Cfg.Profiles["bare"] = Profile{GGUF: gguf, Ctx: 32768, MiB: 7000, Fit: true}
	b.Cfg.Models["big:35b"] = "bare"
	up := httptest.NewServer(h)
	t.Cleanup(up.Close)
	u, _ := url.Parse(up.URL)
	b.Turbo.Port, _ = strconv.Atoi(u.Port())
	b.Turbo.cmd, b.Turbo.profile = fakeCmd(), "bare"
	s, err := NewServer(b)
	if err != nil {
		t.Fatal(err)
	}
	return s
}

// fakeCmd stands in for the running child; this test process is its pid.
func fakeCmd() *exec.Cmd {
	return &exec.Cmd{Process: &os.Process{Pid: os.Getpid()}}
}

func post(s *Server, path, body string) *httptest.ResponseRecorder {
	w := httptest.NewRecorder()
	s.ServeHTTP(w, httptest.NewRequest("POST", path, strings.NewReader(body)))
	return w
}

func sse(w http.ResponseWriter, events ...string) {
	for _, e := range events {
		io.WriteString(w, "data: "+e+"\n\n")
	}
}

func TestNativeChatStreams(t *testing.T) {
	var got map[string]any
	s := ggufServer(t, func(w http.ResponseWriter, r *http.Request) {
		json.NewDecoder(r.Body).Decode(&got)
		sse(w, `{"choices":[{"delta":{"reasoning_content":"hm"}}]}`, `{"choices":[{"delta":{"content":"hel"}}]}`,
			`{"choices":[{"delta":{"content":"lo"}}]}`,
			`{"choices":[{"delta":{},"finish_reason":"length"}],"timings":{"cache_n":3,"prompt_n":4,"prompt_ms":2,"predicted_n":9,"predicted_ms":5}}`, "[DONE]")
	})
	w := post(s, "/api/chat", `{"model":"big:35b","think":false,"options":{"num_predict":7,"num_ctx":9},"messages":[{"role":"user","content":"hi"}]}`)
	lines := strings.Split(strings.TrimSpace(w.Body.String()), "\n")
	if len(lines) != 4 || !strings.Contains(lines[0], `"thinking":"hm"`) || !strings.Contains(lines[1], `"content":"hel"`) {
		t.Fatalf("frames: %s", w.Body)
	}
	var last map[string]any
	json.Unmarshal([]byte(lines[3]), &last)
	if last["done"] != true || last["done_reason"] != "length" || last["prompt_eval_count"] != 7.0 || last["eval_count"] != 9.0 || last["model"] != "big:35b" {
		t.Errorf("last frame: %v", last)
	}
	if got["max_tokens"] != 7.0 || got["num_ctx"] != nil || got["chat_template_kwargs"].(map[string]any)["enable_thinking"] != false {
		t.Errorf("upstream request: %v", got)
	}
}

func TestNativeCutStreamIsAnError(t *testing.T) {
	s := ggufServer(t, func(w http.ResponseWriter, r *http.Request) { sse(w, `{"choices":[{"delta":{"content":"hal"}}]}`) })
	w := post(s, "/api/chat", `{"model":"big:35b","messages":[{"role":"user","content":"hi"}]}`)
	if strings.Contains(w.Body.String(), `"done":true`) || !strings.Contains(w.Body.String(), `"error"`) {
		t.Errorf("a cut answer looked complete: %s", w.Body)
	}
	if w := post(s, "/api/generate", `{"model":"big:35b","stream":false,"prompt":"hi"}`); w.Code != 502 {
		t.Errorf("non-stream cut: %d %s", w.Code, w.Body)
	}
}

func TestNativeToolCallRoundTrip(t *testing.T) {
	var got map[string]any
	s := ggufServer(t, func(w http.ResponseWriter, r *http.Request) {
		json.NewDecoder(r.Body).Decode(&got)
		sse(w, `{"choices":[{"delta":{"tool_calls":[{"index":0,"id":"x","function":{"name":"add","arguments":"{\"a\":"}}]}}]}`,
			`{"choices":[{"delta":{"tool_calls":[{"index":0,"function":{"arguments":"1}"}}]},"finish_reason":"tool_calls"}]}`, "[DONE]")
	})
	w := post(s, "/api/chat", `{"model":"big:35b","stream":false,"messages":[{"role":"user","content":"q"},
		{"role":"assistant","tool_calls":[{"function":{"name":"add","arguments":{"a":2}}}]},{"role":"tool","content":"2"}]}`)
	if !strings.Contains(w.Body.String(), `"arguments":{"a":1}`) {
		t.Errorf("answer: %s", w.Body)
	}
	ms := got["messages"].([]any)
	tc := ms[1].(map[string]any)["tool_calls"].([]any)[0].(map[string]any)
	if tc["function"].(map[string]any)["arguments"] != `{"a":2}` || tc["id"] == "" || ms[2].(map[string]any)["tool_call_id"] != tc["id"] {
		t.Errorf("upstream messages: %v", ms)
	}
}

func TestBareGGUFRefusals(t *testing.T) {
	s := ggufServer(t, func(w http.ResponseWriter, r *http.Request) { t.Error("reached llama-server") })
	if w := post(s, "/api/embed", `{"model":"big:35b","input":"x"}`); w.Code != 400 {
		t.Errorf("embed: %d", w.Code)
	}
	if w := post(s, "/api/chat", `{"model":"big:35b","messages":[{"role":"user","content":"x","images":["aa"]}]}`); w.Code != 400 {
		t.Errorf("image: %d", w.Code)
	}
	if w := post(s, "/api/generate", `{"model":"big:35b"}`); !strings.Contains(w.Body.String(), `"done_reason":"load"`) {
		t.Errorf("load: %s", w.Body)
	}
	if w := post(s, "/api/show", `{"model":"big:35b"}`); !strings.Contains(w.Body.String(), "32768") {
		t.Errorf("show: %s", w.Body)
	}
}

func TestListingIncludesBareGGUF(t *testing.T) {
	s := ggufServer(t, nil)
	ol := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path == "/api/tags" {
			io.WriteString(w, `{"models":[{"name":"a:1b"}]}`)
		} else {
			io.WriteString(w, `{"data":[{"id":"a:1b"}]}`)
		}
	}))
	defer ol.Close()
	s.B.Cfg.Ollama = ol.URL
	for path, want := range map[string]string{"/api/tags": `"size":15`, "/v1/models": `"id":"big:35b"`} {
		w := httptest.NewRecorder()
		s.ServeHTTP(w, httptest.NewRequest("GET", path, nil))
		if !strings.Contains(w.Body.String(), "big:35b") || !strings.Contains(w.Body.String(), want) {
			t.Errorf("%s: %s", path, w.Body)
		}
	}
}

func TestProfilePortReachesTheRunningServer(t *testing.T) {
	s := ggufServer(t, func(w http.ResponseWriter, r *http.Request) { io.WriteString(w, "from own port") })
	s.B.Turbo.curPort, s.B.Turbo.Port = s.B.Turbo.Port, 1
	if w := post(s, "/v1/chat/completions", `{"model":"big:35b"}`); w.Body.String() != "from own port" {
		t.Errorf("%d %s", w.Code, w.Body)
	}
	cfg := filepath.Join(t.TempDir(), "c.json")
	os.WriteFile(cfg, []byte(`{"profiles":{"x":{"gguf":"/m","llama_server":"/b"}}}`), 0o644)
	if _, err := Load(cfg); err == nil {
		t.Error("a profile with its own build and no port was accepted")
	}
}

func TestArgsFitLeavesPlacementAlone(t *testing.T) {
	tb := &Turbo{Port: 1}
	fit, err := tb.Args("bare", Profile{GGUF: "/m.gguf", Ctx: 4096, Fit: true, ExtraArgs: []string{"--moe-cache-fit"}}, []string{"big:35b"})
	if err != nil {
		t.Fatal(err)
	}
	if slices.Contains(fit, "-ngl") || slices.Contains(fit, "-ctk") || fit[len(fit)-1] != "--moe-cache-fit" {
		t.Errorf("fit args: %v", fit)
	}
	normal, _ := tb.Args("p", Profile{GGUF: "/m.gguf", Ctx: 4096, CacheK: "q8_0", CacheV: "q8_0"}, nil)
	if !slices.Contains(normal, "-ngl") || !slices.Contains(normal, "-ctk") {
		t.Errorf("normal args: %v", normal)
	}
}
