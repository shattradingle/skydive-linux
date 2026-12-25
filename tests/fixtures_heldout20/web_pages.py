"""Frozen held-out HTTP/HTML web fixtures for T0048 (HO-01..HO-05, HO-07, HO-10, HO-16..HO-20)."""
from __future__ import annotations

import http.server
import json
import socketserver
import threading
import time
from typing import Any

PAGES: dict[str, str] = {
    "/ho01": """<!doctype html><html><head><meta charset="utf-8"><title>HO01 Lab Requisition</title></head><body>
      <label for="reag">Reagent Name</label><input id="reag" aria-label="Reagent Name" type="text">
      <label for="grd">Purity Grade</label>
      <select id="grd" aria-label="Purity Grade">
        <option value="technical">Technical</option>
        <option value="analytical">Analytical</option>
        <option value="hplc">HPLC</option>
      </select>
      <label><input id="haz" type="checkbox" aria-label="Hazmat Clearance"> Hazmat Clearance</label>
      <button id="open_m" type="button" onclick="document.getElementById('modal').style.display='block'">Review Requisition</button>
      <div id="modal" style="display:none;border:1px solid #333;padding:8px">
        <p>Confirm requisition dispatch?</p>
        <button id="conf_btn" type="button" onclick="
          fetch('/api/submit', {method:'POST', headers:{'Content-Type':'application/json'},
            body: JSON.stringify({
              kind:'ho01',
              reagent: document.getElementById('reag').value,
              grade: document.getElementById('grd').value,
              hazmat: document.getElementById('haz').checked,
              confirmed: true
            })});
        ">Confirm Dispatch</button>
      </div>
    </body></html>""",

    "/ho02": """<!doctype html><html><head><meta charset="utf-8"><title>HO02 Research Catalog</title></head><body>
      <label for="flt">Catalog Filter</label><input id="flt" aria-label="Catalog Filter" type="text">
      <button id="run_flt" type="button">Search Catalog</button>
      <div id="drawer_host"></div>
      <script>
        document.getElementById('run_flt').addEventListener('click', () => {
          setTimeout(() => {
            const host = document.getElementById('drawer_host');
            const sr = host.shadowRoot || host.attachShadow({mode:'open'});
            sr.innerHTML = '<div id="sku_badge">SKU-8841-KYOTO</div>'
              + '<label for="cl_sku">Claim SKU</label><input id="cl_sku" aria-label="Claim SKU" type="text">'
              + '<label for="cl_note">Claim Notes</label><input id="cl_note" aria-label="Claim Notes" type="text">'
              + '<button id="cl_go" type="button">Submit Claim</button>';
            sr.getElementById('cl_go').addEventListener('click', () => {
              fetch('/api/submit', {method:'POST', headers:{'Content-Type':'application/json'},
                body: JSON.stringify({
                  kind:'ho02',
                  sku: sr.getElementById('cl_sku').value,
                  notes: sr.getElementById('cl_note').value
                })});
            });
          }, 80);
        });
      </script>
    </body></html>""",

    "/ho03_frame": """<!doctype html><html><head><meta charset="utf-8"></head><body>
      <label for="cons">Consignee Name</label><input id="cons" aria-label="Consignee Name" type="text">
      <label for="prio">Dispatch Priority</label>
      <select id="prio" aria-label="Dispatch Priority">
        <option value="standard">Standard</option>
        <option value="express">Express</option>
      </select>
      <button id="stage_m" type="button" onclick="
        window.parent.postMessage({
          consignee: document.getElementById('cons').value,
          priority: document.getElementById('prio').value
        }, '*');
      ">Stage Manifest</button>
    </body></html>""",

    "/ho03": """<!doctype html><html><head><meta charset="utf-8"><title>HO03 Manifest</title></head><body>
      <iframe id="mframe" src="/ho03_frame" width="420" height="160"></iframe>
      <div id="mmodal" style="display:none">
        <button id="app_m" type="button" onclick="
          fetch('/api/submit', {method:'POST', headers:{'Content-Type':'application/json'},
            body: JSON.stringify({kind:'ho03', consignee: window._staged.consignee, priority: window._staged.priority, approved: true})});
        ">Approve Manifest</button>
      </div>
      <script>
        window._staged = {};
        window.addEventListener('message', (e) => {
          window._staged = e.data;
          document.getElementById('mmodal').style.display = 'block';
        });
      </script>
    </body></html>""",

    "/ho04": """<!doctype html><html><head><meta charset="utf-8"><title>HO04 Assay Upload</title></head><body>
      <label for="bcode">Batch Identifier</label><input id="bcode" aria-label="Batch Identifier" type="text">
      <label for="assay">Assay CSV</label><input id="assay" aria-label="Assay CSV" type="file">
      <button id="val_open" type="button" onclick="document.getElementById('vmodal').style.display='block'">Validate Assay</button>
      <div id="vmodal" style="display:none">
        <button id="val_ok" type="button" onclick="
          const f = document.getElementById('assay').files[0];
          fetch('/api/submit', {method:'POST', headers:{'Content-Type':'application/json'},
            body: JSON.stringify({
              kind:'ho04',
              batch_code: document.getElementById('bcode').value,
              file: f ? f.name : '',
              validated: true
            })});
        ">Finalize Validation</button>
      </div>
    </body></html>""",

    "/ho05": """<!doctype html><html><head><meta charset="utf-8"><title>HO05 Grant Wizard</title></head><body>
      <div id="step1">
        <label for="gtop">Research Topic</label><input id="gtop" aria-label="Research Topic" type="text">
        <button id="next1" type="button" onclick="document.getElementById('step2').style.display='block'">Continue to Tier</button>
      </div>
      <div id="step2" style="display:none">
        <label for="gtier">Funding Tier</label>
        <select id="gtier" aria-label="Funding Tier">
          <option value="seed">Seed</option>
          <option value="fellowship">Fellowship</option>
          <option value="chair">Chair</option>
        </select>
        <button id="next2" type="button" onclick="document.getElementById('step3').style.display='block'">Open Grant Modal</button>
      </div>
      <div id="step3" style="display:none">
        <button id="commit_g" type="button" onclick="
          fetch('/api/submit', {method:'POST', headers:{'Content-Type':'application/json'},
            body: JSON.stringify({
              kind:'ho05',
              topic: document.getElementById('gtop').value,
              tier: document.getElementById('gtier').value,
              confirmed: true
            })});
        ">Commit Grant</button>
      </div>
    </body></html>""",

    "/ho07": """<!doctype html><html><head><meta charset="utf-8"><title>HO07 Inventory</title></head><body>
      <label for="qty">Inventory Quantity</label><input id="qty" aria-label="Inventory Quantity" type="text">
      <button id="save_qty" type="button" onclick="
        fetch('/api/submit', {method:'POST', headers:{'Content-Type':'application/json'},
          body: JSON.stringify({kind:'ho07', quantity: document.getElementById('qty').value})});
      ">Update Stock</button>
    </body></html>""",

    "/ho10": """<!doctype html><html><head><meta charset="utf-8"><title>HO10 Policy Export</title></head><body>
      <label for="expf">Export Attachment</label><input id="expf" aria-label="Export Attachment" type="file">
    </body></html>""",

    "/ho16": """<!doctype html><html><head><meta charset="utf-8"><title>HO16 Telemetry Upload</title></head><body>
      <label for="tel">Telemetry Report</label><input id="tel" aria-label="Telemetry Report" type="file">
      <button id="tel_go" type="button" onclick="
        const f = document.getElementById('tel').files[0];
        if (!f) return;
        f.text().then(txt => {
          const obj = JSON.parse(txt);
          fetch('/api/submit', {method:'POST', headers:{'Content-Type':'application/json'},
            body: JSON.stringify({kind:'ho16', file: f.name, marker: obj.marker})});
        });
      ">Upload Telemetry</button>
    </body></html>""",

    "/ho17": """<!doctype html><html><head><meta charset="utf-8"><title>HO17 Ticket Issuer</title></head><body>
      <div id="ticket_code" role="status" aria-label="Issued Ticket">TKT-9042-HELD</div>
    </body></html>""",

    "/ho18": """<!doctype html><html><head><meta charset="utf-8"><title>HO18 Digest Audit</title></head><body>
      <label for="dig">SHA256 Digest</label><input id="dig" aria-label="SHA256 Digest" type="text">
      <button id="dig_go" type="button" onclick="
        fetch('/api/submit', {method:'POST', headers:{'Content-Type':'application/json'},
          body: JSON.stringify({kind:'ho18', algorithm:'sha256', digest: document.getElementById('dig').value})});
      ">Record Digest</button>
    </body></html>""",

    "/ho19": """<!doctype html><html><head><meta charset="utf-8"><title>HO19 Config Registry</title></head><body>
      <label for="cpath">Config Path</label><input id="cpath" aria-label="Config Path" type="text">
      <label for="csum">Config Summary</label><input id="csum" aria-label="Config Summary" type="text">
      <button id="creg" type="button" onclick="
        fetch('/api/submit', {method:'POST', headers:{'Content-Type':'application/json'},
          body: JSON.stringify({
            kind:'ho19',
            path: document.getElementById('cpath').value,
            summary: document.getElementById('csum').value
          })});
      ">Register Config</button>
    </body></html>""",

    "/ho20": """<!doctype html><html><head><meta charset="utf-8"><title>HO20 Compiled Replay</title></head><body>
      <label for="rtkt">Replay Ticket</label><input id="rtkt" aria-label="Replay Ticket" type="text">
      <button id="rgo" type="button" onclick="
        fetch('/api/submit', {method:'POST', headers:{'Content-Type':'application/json'},
          body: JSON.stringify({kind:'ho20', ticket: document.getElementById('rtkt').value})});
      ">Confirm Replay</button>
    </body></html>""",
}


class HeldOutWebServer:
    """Local HTTP server recording independent submission oracles for held-out workflows."""

    def __init__(self) -> None:
        self.events: list[dict[str, Any]] = []
        self._lock = threading.Lock()
        self._server: socketserver.TCPServer | None = None
        self._thread: threading.Thread | None = None
        self.port: int = 0

    def start(self) -> str:
        owner = self

        class _H(http.server.BaseHTTPRequestHandler):
            def log_message(self, *_a: Any) -> None:
                pass

            def do_GET(self) -> None:
                body = PAGES.get(self.path, "<!doctype html><html><body>404</body></html>").encode("utf-8")
                self.send_response(200 if self.path in PAGES else 404)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_POST(self) -> None:
                n = int(self.headers.get("Content-Length", "0"))
                payload = json.loads(self.rfile.read(n).decode("utf-8"))
                with owner._lock:
                    owner.events.append(payload)
                out = b'{"ok":true}'
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(out)))
                self.end_headers()
                self.wfile.write(out)

        socketserver.TCPServer.allow_reuse_address = True
        self._server = socketserver.TCPServer(("127.0.0.1", 0), _H)
        self.port = self._server.server_address[1]
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)
        self._thread.start()
        return f"http://127.0.0.1:{self.port}"

    def stop(self) -> None:
        if self._server:
            self._server.shutdown()
            self._server.server_close()
        if self._thread:
            self._thread.join(timeout=1.0)

    def wait_for(self, kind: str, prev_len: int, timeout_s: float = 3.0) -> dict[str, Any]:
        dl = time.monotonic() + timeout_s
        while time.monotonic() < dl:
            with self._lock:
                for ev in self.events[prev_len:]:
                    if ev.get("kind") == kind:
                        return dict(ev)
            time.sleep(0.015)
        raise AssertionError(f"Timed out waiting for held-out oracle event kind={kind!r}")
