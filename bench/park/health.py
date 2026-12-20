# Stand-in for hotline-calld /health. State file holds the JSON to serve.
import http.server, sys, pathlib
st = pathlib.Path(sys.argv[2])
class H(http.server.BaseHTTPRequestHandler):
    def do_GET(self):
        b = st.read_bytes(); self.send_response(200); self.send_header("content-type","application/json"); self.end_headers(); self.wfile.write(b)
    def log_message(self,*a): pass
http.server.HTTPServer(("127.0.0.1", int(sys.argv[1])), H).serve_forever()
