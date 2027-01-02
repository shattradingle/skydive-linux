# How Seatbox works

## One process per Wayland connection

[The native daemon](native/seatbox_wl.c) keeps a Wayland connection, a shared-memory buffer and a TurboJPEG compressor between commands. It needs a compositor that exposes screencopy and the virtual input protocols. `PING` reports those capabilities separately. A compositor may allow capture while denying keyboard or pointer control.

`CAP` requests a fresh frame, corrects its orientation, scales it and optionally draws a cursor. The daemon hashes every byte of the final pixel buffer. A candidate JPEG cache hit must also match the encoding parameters, geometry and exact pixels. The hash is a change detector, not an integrity guarantee. Capturing a static screen still costs a compositor round trip and a scan of the pixels.

`CAP_DIFF` keeps a separate full-resolution reference. On a matching baseline, it compares rows and searches changed rows for the left and right edges. Moving a synthetic cursor dirties both positions. The daemon sends the bounding rectangle as a JPEG, or zero image bytes for an unchanged screen. It sends the whole screen for an unknown baseline, a geometry change or a rectangle covering over 65% of the image. The returned hash describes the full current frame. Return that hash with the next request. Restart with a deliberately mismatched hash if a patch was lost.

A capture reply has one JSON line followed immediately by the announced byte count. Commands are serialized on each connection. Abandoning a read can leave binary data in the stream, so the Python client terminates that connection on cancellation or timeout. The daemon tracks held keys and buttons and attempts to release them on shutdown. A client that loses the connection should take a fresh observation.

## Choosing an action

The Python [executor](seatbox/executor.py) validates actions and policy before dispatch. The [router](seatbox/router.py) uses selectors and named controls for DOM and accessibility actions. Terminal commands require explicit launch permission. A visual target can use tracking or pointing when the relevant adapters are available. A failed mutation can have side effects even when its reply is lost. Retrying through a second adapter could click twice.

A receipt distinguishes dispatch from a confirmed outcome. Exact text readback can verify a field write. An accessibility button action by itself only indicates dispatch. An explicit postcondition can check an application change. A batch stops at the first failure and reports the completed prefix. It cannot undo earlier steps.

## Session boundaries

A private seat starts Sway with a headless output, a separate runtime directory and a session bus. Its accessibility worker connects to that seat’s registry in a separate process because libatspi caches the bus connection. If the worker is unavailable, querying the host tree would expose the wrong desktop. The seat manager tracks child processes for shutdown.

Omitting `seat_id` in a tool call selects the host. The observation fence, input guard and human baton serve different purposes. A fence catches stale actions. The guard can detect certain changes in focus and pointer position. A baton pause blocks agent actions until explicit resumption with a fresh observation.

Seat separation does not restrict network or filesystem access. Use a dedicated account or container when those resources need protection. Accessibility-based screenshot masking depends on what the app reports. Keep credentials out of fixtures, logs and model requests.

## Trade-offs

Full-frame comparisons spend memory bandwidth to avoid stale JPEGs. On changing scenes the encoder runs every time. On a static scene the cache saves encoding work. The [published measurements](README.md#benchmarks) separate those cases. Raw Xvfb comparison data lives in [docs/benchmarks/seatbox_vs_xvfb_raw.csv](docs/benchmarks/seatbox_vs_xvfb_raw.csv). [Evaluation](EVALUATION.md) describes the hardware, checks and reproduction steps.
