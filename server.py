"""
=============================================================================
Credit Card Fraud Detection: Interactive Backend & Web Server
=============================================================================
Zero-dependency, production-grade HTTP Server based on Python's http.server.
Serves:
1. REST APIs:
   - POST /api/predict: Real-time fraud scoring & risk analysis
   - GET  /api/scenarios: Test scenario library
   - GET  /api/benchmarks: Model comparison benchmarks & confusion matrices
   - GET  /api/sample_stream: Realistic streaming transaction batch
   - POST /api/batch_predict: Batch evaluation
2. Web Dashboard UI (index.html, app.js, style.css)
=============================================================================
"""

import os
import sys
import json
import urllib.parse
from http.server import ThreadingHTTPServer, SimpleHTTPRequestHandler

from fraud_detector_engine import FraudDetectionEngine
from data_generator import generate_credit_card_data

HOST = os.environ.get("HOST", "0.0.0.0")
PORT = int(os.environ.get("PORT", 8080))
engine = FraudDetectionEngine("fraud_mlp_weights.json")


class FraudServerHandler(SimpleHTTPRequestHandler):
    def end_headers(self):
        # Enable CORS and disable aggressive caching for local dashboard development
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        self.send_header("Cache-Control", "no-cache, no-store, must-revalidate")
        super().end_headers()

    def do_OPTIONS(self):
        self.send_response(200)
        self.end_headers()

    def send_json(self, data, status_code=200):
        body = json.dumps(data).encode("utf-8")
        self.send_response(status_code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        parsed = urllib.parse.urlparse(self.path)
        path = parsed.path

        if path == "/api/status" or path == "/health":
            self.send_json({
                "status": "online",
                "model_loaded": True,
                "architecture": engine.model.layer_sizes,
                "optimal_threshold": engine.model.optimal_threshold
            })
        elif path == "/api/scenarios":
            self.send_json(engine.get_preset_scenarios())
        elif path == "/api/benchmarks":
            if os.path.exists("benchmark_results.json"):
                with open("benchmark_results.json", "r") as f:
                    benchmarks = json.load(f)
                self.send_json(benchmarks)
            else:
                self.send_json({"error": "Benchmarks not yet generated"}, status_code=404)
        elif path == "/api/sample_stream":
            # Generate 15 simulated transactions with mixed fraud / normal
            df_stream = generate_credit_card_data(n_samples=15, fraud_ratio=0.20, random_state=int(os.urandom(2).hex(), 16))
            items = []
            for _, row in df_stream.iterrows():
                amt = float(row["Amount"])
                t_sec = float(row["Time"])
                v_feat = [float(row[f"V{i}"]) for i in range(1, 29)]
                analysis = engine.analyze_transaction(amt, t_sec, v_feat)
                analysis["actual_label"] = int(row["Class"])
                items.append(analysis)
            self.send_json(items)
        else:
            # Fall back to standard static file serving (index.html, etc.)
            super().do_GET()

    def do_POST(self):
        parsed = urllib.parse.urlparse(self.path)
        path = parsed.path

        content_length = int(self.headers.get("Content-Length", 0))
        body_bytes = self.rfile.read(content_length)

        try:
            payload = json.loads(body_bytes.decode("utf-8")) if body_bytes else {}
        except Exception as e:
            self.send_json({"error": f"Invalid JSON body: {str(e)}"}, status_code=400)
            return

        if path == "/api/predict":
            amount = float(payload.get("amount", 50.0))
            time_sec = float(payload.get("time_sec", 43200.0))
            v_features = payload.get("v_features", [0.0] * 28)
            scenario = payload.get("scenario", "Real-Time User Input")

            result = engine.analyze_transaction(amount, time_sec, v_features, scenario)
            self.send_json(result)

        elif path == "/api/batch_predict":
            transactions = payload.get("transactions", [])
            results = []
            for tx in transactions:
                amt = float(tx.get("amount", 25.0))
                t_sec = float(tx.get("time_sec", 40000.0))
                v_f = tx.get("v_features", [0.0] * 28)
                sc = tx.get("scenario", "Batch Transaction")
                res = engine.analyze_transaction(amt, t_sec, v_f, sc)
                results.append(res)
            self.send_json({"total": len(results), "results": results})

        else:
            self.send_json({"error": "Endpoint not found"}, status_code=404)


def run_server(port=PORT, host=HOST):
    # Ensure current directory is root for static files
    server_address = (host, port)
    httpd = ThreadingHTTPServer(server_address, FraudServerHandler)
    print(f"\n==================================================================")
    print(f"Credit Card Fraud Detection Web UI & API Server")
    print(f"Serving at: http://{host}:{port}")
    print(f"Press Ctrl+C to terminate the server.")
    print(f"==================================================================\n")
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down server cleanly.")
        httpd.server_close()


if __name__ == "__main__":
    port_arg = int(sys.argv[1]) if len(sys.argv) > 1 else PORT
    run_server(port=port_arg, host=HOST)
