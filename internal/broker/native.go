package broker

import (
	"bufio"
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"strings"
	"time"
)

// Ollama-native /api/chat and /api/generate for a profile that has no ollama
// model behind it (Profile.GGUF only). Stock ollama cannot serve those, so the
// request is translated to llama-server's /v1/chat/completions and the answer
// back. Profiles with an ollama_model keep going to stock ollama.

var optionNames = map[string]string{
	"temperature": "temperature", "top_k": "top_k", "top_p": "top_p", "min_p": "min_p",
	"seed": "seed", "stop": "stop", "num_predict": "max_tokens", "repeat_penalty": "repeat_penalty",
	"repeat_last_n": "repeat_last_n", "presence_penalty": "presence_penalty", "frequency_penalty": "frequency_penalty",
}

func nativePath(path string) bool { return path == "/api/chat" || path == "/api/generate" }

// toOpenAI translates an ollama-native request. empty means there is nothing to
// generate: ollama clients send that to load or unload a model.
func toOpenAI(path string, m map[string]any) (out map[string]any, empty bool, err error) {
	var msgs []any
	if path == "/api/generate" {
		if sys, _ := m["system"].(string); sys != "" {
			msgs = append(msgs, map[string]any{"role": "system", "content": sys})
		}
		prompt, _ := m["prompt"].(string)
		if prompt == "" {
			return nil, true, nil
		}
		msgs = append(msgs, map[string]any{"role": "user", "content": prompt, "images": m["images"]})
	} else {
		msgs, _ = m["messages"].([]any)
		if len(msgs) == 0 {
			return nil, true, nil
		}
	}
	conv := make([]any, 0, len(msgs))
	var pending []string // ids of tool calls not answered yet, in order
	calls := 0
	for i, x := range msgs {
		in, ok := x.(map[string]any)
		if !ok {
			return nil, false, fmt.Errorf("messages[%d] is not an object", i)
		}
		if imgs, _ := in["images"].([]any); len(imgs) > 0 {
			return nil, false, fmt.Errorf("this model is served without image input")
		}
		msg := map[string]any{"role": in["role"], "content": in["content"]}
		if msg["content"] == nil {
			msg["content"] = ""
		}
		if th, _ := in["thinking"].(string); th != "" {
			msg["reasoning_content"] = th
		}
		if tcs, _ := in["tool_calls"].([]any); len(tcs) > 0 {
			pending = nil
			var conved []any
			for _, tc := range tcs {
				o, _ := tc.(map[string]any)
				fn, _ := o["function"].(map[string]any)
				id, _ := o["id"].(string)
				if id == "" {
					id = fmt.Sprintf("call_%d", calls)
				}
				calls++
				pending = append(pending, id)
				args, isStr := fn["arguments"].(string) // ollama sends an object, OpenAI a string
				if !isStr {
					b, _ := json.Marshal(fn["arguments"])
					args = string(b)
				}
				conved = append(conved, map[string]any{"id": id, "type": "function",
					"function": map[string]any{"name": fn["name"], "arguments": args}})
			}
			msg["tool_calls"] = conved
		}
		if in["role"] == "tool" {
			id, _ := in["tool_call_id"].(string)
			if id == "" && len(pending) > 0 {
				id, pending = pending[0], pending[1:]
			}
			msg["tool_call_id"] = id
		}
		conv = append(conv, msg)
	}
	out = map[string]any{"model": m["model"], "messages": conv, "stream": true,
		"stream_options": map[string]any{"include_usage": true}}
	if t, ok := m["tools"].([]any); ok && len(t) > 0 {
		out["tools"] = t
	}
	opts, _ := m["options"].(map[string]any)
	for k, v := range opts {
		if n, ok := optionNames[k]; ok {
			out[n] = v
		}
	}
	if th, ok := m["think"].(bool); ok {
		out["chat_template_kwargs"] = map[string]any{"enable_thinking": th}
	}
	switch f := m["format"].(type) {
	case string:
		if f == "json" {
			out["response_format"] = map[string]any{"type": "json_object"}
		}
	case map[string]any:
		out["response_format"] = map[string]any{"type": "json_schema", "json_schema": map[string]any{"name": "format", "schema": f}}
	}
	return out, false, nil
}

type sseChunk struct {
	Choices []struct {
		Delta struct {
			Content   string `json:"content"`
			Reasoning string `json:"reasoning_content"`
			ToolCalls []struct {
				Index    int    `json:"index"`
				ID       string `json:"id"`
				Function struct {
					Name      string `json:"name"`
					Arguments string `json:"arguments"`
				} `json:"function"`
			} `json:"tool_calls"`
		} `json:"delta"`
		FinishReason string `json:"finish_reason"`
	} `json:"choices"`
	Timings *struct {
		CacheN      int     `json:"cache_n"`
		PromptN     int     `json:"prompt_n"`
		PromptMS    float64 `json:"prompt_ms"`
		PredictedN  int     `json:"predicted_n"`
		PredictedMS float64 `json:"predicted_ms"`
	} `json:"timings"`
	Error *struct {
		Message string `json:"message"`
	} `json:"error"`
}

// native runs one translated request against llama-server and answers in
// ollama's shape: NDJSON when streaming (ollama's default), else one object.
func (s *Server) native(ctx context.Context, w http.ResponseWriter, path, name string, m, req map[string]any) {
	stream := true
	if v, ok := m["stream"].(bool); ok {
		stream = v
	}
	start := time.Now()
	body, _ := json.Marshal(req)
	hr, err := http.NewRequestWithContext(ctx, "POST", s.B.Turbo.URL()+"/v1/chat/completions", bytes.NewReader(body))
	if err != nil {
		jsonErr(w, 500, err.Error())
		return
	}
	hr.Header.Set("Content-Type", "application/json")
	resp, err := http.DefaultClient.Do(hr) // no client timeout: a long answer is normal
	if err != nil {
		jsonErr(w, http.StatusBadGateway, "gpu-share: llama-server: "+err.Error())
		return
	}
	defer resp.Body.Close()
	if resp.StatusCode != 200 {
		b, _ := io.ReadAll(io.LimitReader(resp.Body, 64<<10))
		var e sseChunk
		msg := string(b)
		if json.Unmarshal(b, &e) == nil && e.Error != nil {
			msg = e.Error.Message
		}
		jsonErr(w, resp.StatusCode, msg)
		return
	}

	chat := path == "/api/chat"
	frame := func(content, thinking string, tools []any, done bool) map[string]any {
		f := map[string]any{"model": name, "created_at": time.Now().UTC().Format(time.RFC3339Nano), "done": done}
		if !chat {
			f["response"] = content
			if thinking != "" {
				f["thinking"] = thinking
			}
			return f
		}
		msg := map[string]any{"role": "assistant", "content": content}
		if thinking != "" {
			msg["thinking"] = thinking
		}
		if len(tools) > 0 {
			msg["tool_calls"] = tools
		}
		f["message"] = msg
		return f
	}
	enc := json.NewEncoder(w)
	emit := func(f map[string]any) {
		enc.Encode(f)
		if fl, ok := w.(http.Flusher); ok {
			fl.Flush()
		}
	}
	if stream {
		w.Header().Set("Content-Type", "application/x-ndjson")
	}

	type call struct {
		id, name string
		args     strings.Builder
	}
	var calls []*call
	var content, thinking strings.Builder
	var last sseChunk
	reason, finished := "stop", false
	fail := func(msg string) {
		if stream {
			emit(map[string]any{"error": msg})
		} else {
			jsonErr(w, http.StatusBadGateway, msg)
		}
	}
	rd := bufio.NewReader(resp.Body)
	for {
		line, rerr := rd.ReadString('\n')
		if data, ok := strings.CutPrefix(strings.TrimSpace(line), "data:"); ok {
			data = strings.TrimSpace(data)
			if data == "[DONE]" {
				finished = true
				break
			}
			var c sseChunk
			if json.Unmarshal([]byte(data), &c) == nil {
				if c.Error != nil {
					fail(c.Error.Message)
					return
				}
				if c.Timings != nil {
					last.Timings = c.Timings
				}
				for _, ch := range c.Choices {
					if ch.FinishReason == "length" {
						reason = "length"
					}
					d := ch.Delta
					for _, tc := range d.ToolCalls {
						if tc.Index < 0 || tc.Index > len(calls) {
							continue
						}
						if tc.Index == len(calls) {
							calls = append(calls, &call{})
						}
						k := calls[tc.Index]
						if tc.ID != "" {
							k.id = tc.ID
						}
						k.name += tc.Function.Name
						k.args.WriteString(tc.Function.Arguments)
					}
					if d.Content == "" && d.Reasoning == "" {
						continue
					}
					if stream {
						emit(frame(d.Content, d.Reasoning, nil, false))
					} else {
						content.WriteString(d.Content)
						thinking.WriteString(d.Reasoning)
					}
				}
			}
		}
		if rerr != nil {
			break
		}
	}
	if !finished {
		// llama-server died or was stopped (a phone call): never report a cut answer as complete.
		fail("gpu-share: llama-server closed the stream before the answer was complete")
		return
	}
	var tools []any
	for _, k := range calls {
		var args any = map[string]any{}
		if a := k.args.String(); a != "" && json.Unmarshal([]byte(a), &args) != nil {
			fail("gpu-share: the model wrote tool arguments that are not valid JSON: " + a)
			return
		}
		tools = append(tools, map[string]any{"id": k.id, "function": map[string]any{"name": k.name, "arguments": args}})
	}
	if stream && len(tools) > 0 {
		emit(frame("", "", tools, false))
		tools = nil
	}
	f := frame(content.String(), thinking.String(), tools, true)
	f["done_reason"] = reason
	f["total_duration"] = time.Since(start).Nanoseconds()
	if t := last.Timings; t != nil {
		f["prompt_eval_count"] = t.PromptN + t.CacheN
		f["prompt_eval_duration"] = int64(t.PromptMS * 1e6)
		f["eval_count"] = t.PredictedN
		f["eval_duration"] = int64(t.PredictedMS * 1e6)
	}
	if !stream {
		w.Header().Set("Content-Type", "application/json")
	}
	emit(f)
}

// nativeEmpty answers ollama's load (empty request) and unload (keep_alive 0).
func nativeEmpty(w http.ResponseWriter, path, name, reason string) {
	f := map[string]any{"model": name, "created_at": time.Now().UTC().Format(time.RFC3339Nano), "done": true, "done_reason": reason}
	if path == "/api/chat" {
		f["message"] = map[string]any{"role": "assistant", "content": ""}
	} else {
		f["response"] = ""
	}
	writeJSON(w, f)
}
