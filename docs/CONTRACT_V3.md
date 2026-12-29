# Seatbox API contract

This reference describes the MCP, HTTP, WebSocket, and CLI interfaces. MCP batches retain v2 fields and include additional receipt fields. Router and job receipts use contract version 3.

## 1. Status Vocabulary & Receipt Contract

### Statuses
- `verified` — independent oracle / readback / predicate confirmed the intended state.
- `executed_unverified` / `completed_unverified` — the action was dispatched without an independent result check.
- `blocked` — preflight / policy / `observation_id` / `HUMAN_HOLD` / lock prevented side effects (`0` OS mutations).
- `interrupted` — `InputGuard` detected human pointer drift, focus steal, or keyboard takeover and released held inputs.
- `failed` — preflight validation, malformed arguments, or execution error.
- `timed_out` — bounded wait / settle / capture deadline exceeded.
- `absent` — target element, procedure, or `seat_id` does not exist.
- `ambiguous` — multiple matching targets found; halted with `0` clicks/writes.
- `protected` — password / secret / 2FA field refused without reading or mutating.
- `unsupported` — adapter or capability does not support the requested operation.
- `unavailable` — dependency, endpoint, compositor, or memory headroom unavailable.
- `unverified` — post-dispatch irreversible or readback check did not confirm convergence.
- `resumed` / `saved` / `ready` / `stopped` — lifecycle state transitions.

### Additive v3 Receipt Fields
Common receipt fields include the following. A batch can be successful with unverified actions. Check each result when the difference matters.
- `ok` (`bool`)
- `status` (`string`)
- `verified` (`bool`)
- `route` (`string`: `ipc_cli | browser_cdp | atspi_direct | visual_tracked | visual_pointed | vlm_fallback | procedure | batch | none`)
- `observation_in` / `observation_out` (`string`)
- `predicate` (`string`)
- `planner_calls` (`int`)
- `image_bytes` (`int`)
- `elapsed_ms` (`float`)

### Backward-Compatible v2 Shims
- Omitting `seat_id` routes to `"host"`.
- Omitting `observation_id` remains accepted on `seatbox_batch` and `seatbox_set_value`.
- Legacy MCP alias `seatbox_ax_state` continues routing to `seatbox_ax`.
- `seatbox_batch` preserves `contract_version: "2"`, `failed_step`, `completed_prefix`, `skipped_suffix`, `rolled_back: false` alongside additive v3 receipt keys.

---

## 2. MCP tools

`seatbox mcp` exposes snapshot, batch, AX, DOM, seat create/list/close, baton pause/resume and input resume. Use `seatbox mcp --all-tools` to enable all 19 entries below. Disabled tools cannot be called. Tool arguments reject unknown fields.

Use `--allow-seat-browser` to permit launching Chromium on private seats and `--cdp-url` for an existing loopback host browser. File predicates and uploads require separate operator permissions via `--file-root` and `--upload-root`. Both flags accept repeated directories. The server reads `SEATBOX_PROCEDURES_PATH`, `SEATBOX_API_BASE`, `SEATBOX_API_KEY` and `SEATBOX_POINTING_URL` from its environment. Keep credentials out of tool arguments.

Private seats isolate compositor and session bus state. Processes still share Unix account privileges. A domain allowlist checks browser actions. Enforce network isolation separately. Image masking depends on accessible controls and bounds. It cannot detect every secret on screen. Raw native captures contain unfiltered pixels.

| Tool | Required Args | Properties & Defaults |
|---|---|---|
| `seatbox_snapshot` | — | `scale` (`0.6667`), `quality` (`82`), `crop` (`[x,y,w,h]`), `coord_space` (`"normalized"`\|`"screen"`), `include_ax` (`false`), `disable_diff` (`false`), `seat_id` |
| `seatbox_batch` | `actions` | `actions` (`array<object>`), `observation_id`, `coord_space` (`"normalized"`), `cursor_speed` (`"fast"`), `settle_ms` (`50` visual / `0` quiet), `snapshot_after` (`true`), `include_ax` (`false`), `seat_id` |
| `seatbox_windows` | — | *(none)* |
| `seatbox_focus` | — | `window_class`, `title`, `address`, `workspace` |
| `seatbox_ax` | — | `app`, `disable_diff` (`false`), `seat_id` |
| `seatbox_run_subtask` | `goal` | `goal`, `model` (`""` -> `SEATBOX_MODEL` or `gpt-4o-mini`), `seat_id`, `include_ax` (`false`), `max_turns` (`15`) |
| `seatbox_set_value` | `value` | `value`, `target`, `element_id`, `app`, `observation_id`, `seat_id` |
| `seatbox_resume` | `observation_id` | `observation_id`, `seat_id` |
| `seatbox_baton_pause` | `reason` | `reason` (`login`\|`2fa`\|`captcha`\|`kyc`\|`approval`), `note` (`""`), `seat_id` |
| `seatbox_baton_resume` | `observation_id` | `observation_id`, `seat_id` |
| `seatbox_seat_create` | — | `width` (`1920`), `height` (`1080`), `scale` (`1.0`), `transform` (`"normal"`), `enable_atspi` (`true`), `seat_id` |
| `seatbox_seat_list` | — | *(none)* |
| `seatbox_seat_close` | `seat_id` | `seat_id` |
| `seatbox_dom` | — | `seat_id`, `max_elements` (`120`), `max_chars` (`4000`), `include_hidden` (`false`) |
| `seatbox_locate` | `description` | `description`, `window`, `crop` (`[x,y,w,h]`), `corroborate` (`false`), `provider` (`"auto"`\|`"local_ocr"`\|`"vlm"`), `observation_id`, `seat_id` |
| `seatbox_procedure_list` | — | *(none)* |
| `seatbox_procedure_save` | `procedure` | `procedure` (`object`) |
| `seatbox_procedure_run` | `name`, `current_app_class`, `current_app_version` | `name`, `params` (`{}`), `current_app_class`, `current_app_version`, `app`, `seat_id` |
| `seatbox_timing` | — | *(none)* |

### MCP Error Codes
- JSON-RPC `-32700`: malformed JSON line.
- JSON-RPC `-32601`: unknown JSON-RPC method.
- `isError: true`: unknown or disabled tool.
- Structured tool JSON `{"ok": false, "status": "failed", "error": "invalid_arguments:..."}`: missing required arg, wrong JSON type, invalid enum, or out-of-range array length.
- Structured tool JSON `{"ok": false, "status": "absent", "error": "seat_not_found:<seat_id>"}`: nonexistent `seat_id`.

---

## 3. HTTP / WebSocket API (`seatbox.server.create_app()`)

| Route | Methods | Purpose |
|---|---|---|
| `/health` | `GET` | Liveness, auth requirement status (`auth_required`), active output dimensions, and timing summary (requires bearer auth when `--auth-token` is set) |
| `/frame.jpg` | `GET` | Capture JPEG frame (optional `seat_id`); returns `X-Seat-Id`, `X-Observation-Id`, `X-Frame-Id`, `X-Generation` (and legacy `X-Frame-Gen`), `X-Frame-Hash` |
| `/ax` | `GET` | Active-window scoped AT-SPI2 accessibility tree snapshot/diff (optional `seat_id`) |
| `/batch` | `POST` | Preflight + fail-fast batch execution (`actions`, optional `observation_id`, `coord_space`, `cursor_speed`, `snapshot_after`, `seat_id`) |
| `/resume` | `POST` | Clear `InputGuard` human-takeover lockout against a fresh `observation_id` (optional `seat_id`) |
| `/baton/status` | `GET` | Inspect `BatonController` state (`ACTIVE_AGENT` \| `HUMAN_HOLD` \| `RESUMING`; optional `seat_id`) |
| `/baton/pause` | `POST` | Pause mutations for `login`/`2fa`/`captcha`/`kyc`/`approval`, release inputs, advance fence (optional `seat_id`) |
| `/baton/resume` | `POST` | Resume from `HUMAN_HOLD` with a fresh post-human `observation_id` (optional `seat_id`) |
| `/seats` | `GET`, `POST` | List or acquire bounded isolated Sway seats via `SwarmSeatHub` (`max_seats`, RAM guard, strict `SeatConfig` validation) |
| `/seats/{seat_id}` | `DELETE` | Release and tear down an isolated seat and its bound runtime |
| `/ws` | `WebSocket` | Low-latency streaming `action` / `snapshot` protocol (optional `seat_id`; strict JSON rejecting `NaN`/`Infinity`, enforcing auth & origin allowlist) |

---

## 4. CLI Subcommands (`seatbox --help`)

- `seatbox doctor [--json]` — Report capture, input, and optional capabilities. Exits `1` when full control is unavailable.
- `seatbox bench` — Steady-state Wayland capture, Hyprland IPC, and SSE parser benchmark.
- `seatbox cap <out>` — Single screenshot capture with cursor overlay.
- `seatbox ax [--app <name>]` — Active-window scoped AT-SPI2 dump.
- `seatbox run "<goal>"` — Streaming vision-action agent loop.
- `seatbox mcp` — Stdio JSON-RPC MCP server.
- `seatbox serve [--host 127.0.0.1] [--port 8799] [--ring] [--allow-remote --auth-token ...]` — HTTP/WS + `SwarmSeatHub` daemon.
- `seatbox win {cap,act,fit}` — Window-scoped capture, dry-run/guarded actions, and floating fit.
- `seatbox proc {list,run,compile,migrate,rollback}` — List, replay or compile parameterized procedures, migrate a store or restore a backup.
