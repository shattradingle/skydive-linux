#define _GNU_SOURCE
#include <errno.h>
#include <fcntl.h>
#include <inttypes.h>
#include <limits.h>
#include <linux/input-event-codes.h>
#include <math.h>
#include <poll.h>
#include <signal.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

#include <turbojpeg.h>
#include <wayland-client.h>
#include <xkbcommon/xkbcommon.h>

#include "gen/virtual-keyboard-unstable-v1-client-protocol.h"
#include "gen/wlr-screencopy-unstable-v1-client-protocol.h"
#include "gen/wlr-virtual-pointer-unstable-v1-client-protocol.h"
#include "gen/xdg-output-unstable-v1-client-protocol.h"

static volatile sig_atomic_t g_stop_requested = 0;
static char g_raw_shm_name[64] = {0};

static void on_term_signal(int sig) {
    (void)sig;
    g_stop_requested = 1;
}

static void cleanup_raw_shm_atexit(void) {
    if (g_raw_shm_name[0] != '\0') {
        shm_unlink(g_raw_shm_name);
        g_raw_shm_name[0] = '\0';
    }
}

static uint64_t now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000ULL + (uint64_t)ts.tv_nsec / 1000000ULL;
}

static uint64_t now_us(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000ULL + (uint64_t)ts.tv_nsec / 1000ULL;
}

static uint64_t epoch_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_REALTIME, &ts);
    return (uint64_t)ts.tv_sec * 1000ULL + (uint64_t)ts.tv_nsec / 1000000ULL;
}

typedef struct {
    unsigned char *jpeg;
    unsigned long jpeg_size;
    uint8_t *pixels;
    size_t pixels_cap;
    uint64_t fhash;
    uint32_t w;
    uint32_t h;
    int rx;
    int ry;
    int format;
    int quality;
    bool is_region;
} JpegCache;

#define MAX_OUTPUTS 16
#define MAX_HELD_BTNS 16
#define MAX_HELD_KEYS 32

typedef struct AppState AppState;

typedef struct {
    AppState *app;
    struct wl_output *wl;
    struct zxdg_output_v1 *xdg;
    uint32_t reg_id;
    uint32_t w;
    uint32_t h;
    int32_t x;
    int32_t y;
    int32_t logical_x;
    int32_t logical_y;
    uint32_t logical_w;
    uint32_t logical_h;
    bool has_logical_size;
    int32_t scale;
    int32_t transform;
    char name[64];
    bool in_use;
} OutputEntry;

struct AppState {
    struct wl_display *display;
    struct wl_registry *registry;
    struct wl_shm *shm;
    struct wl_seat *seat;
    struct wl_output *output;
    struct zxdg_output_manager_v1 *xdg_out_mgr;
    OutputEntry outputs[MAX_OUTPUTS];
    int active_output;
    struct zwlr_screencopy_manager_v1 *screencopy_mgr;
    uint32_t screencopy_ver;
    struct zwlr_virtual_pointer_manager_v1 *vptr_mgr;
    uint32_t vptr_ver;
    struct zwlr_virtual_pointer_v1 *vptr;
    struct zwp_virtual_keyboard_manager_v1 *vkbd_mgr;
    struct zwp_virtual_keyboard_v1 *vkbd;

    uint32_t out_w;
    uint32_t out_h;
    int32_t out_x;
    int32_t out_y;
    uint32_t logical_w;
    uint32_t logical_h;
    int32_t logical_x;
    int32_t logical_y;
    int32_t out_scale;
    int32_t out_transform;
    char out_name[64];
    uint64_t geom_seq;

    /* Watchdog: track held buttons, keys, and modifiers so EOF/signal never leaves stuck input */
    uint32_t held_btns[MAX_HELD_BTNS];
    int n_held_btns;
    uint32_t held_keys[MAX_HELD_KEYS];
    int n_held_keys;
    uint32_t held_mods_dep;
    uint32_t held_mods_lat;
    uint32_t held_mods_loc;
    uint32_t held_mods_grp;

    /* Reused SHM capture buffer */
    int shm_fd;
    void *shm_data;
    size_t shm_size;
    struct wl_shm_pool *shm_pool;
    struct wl_buffer *shm_buf;
    uint32_t buf_w;
    uint32_t buf_h;
    uint32_t buf_stride;
    uint32_t buf_format;

    /* Reused POSIX SHM buffer for CAP_RAW packed RGB24 */
    int raw_shm_fd;
    void *raw_shm_data;
    size_t raw_shm_cap;
    char raw_shm_name[64];

    /* Per-capture state */
    bool cap_pending_copy;
    bool cap_done;
    bool cap_failed;
    uint32_t cap_flags;
    uint32_t cap_w;
    uint32_t cap_h;
    uint32_t cap_stride;
    uint32_t cap_format;

    /* Reused work buffer + upright transform buffer + persistent CAP_DIFF ref + JPEG reuse cache */
    uint8_t *work_buf;
    size_t work_buf_cap;
    uint8_t *rot_buf;
    size_t rot_buf_cap;
    uint8_t *prev_diff_pixels;
    size_t prev_diff_cap;
    uint32_t prev_diff_w;
    uint32_t prev_diff_h;
    uint64_t prev_diff_geom_seq;
    uint64_t prev_diff_hash;
    bool prev_diff_valid;
    JpegCache cache;
    tjhandle tj;
};

static void invalidate_jpeg_cache(AppState *st) {
    if (st->cache.jpeg) {
        tjFree(st->cache.jpeg);
        st->cache.jpeg = NULL;
        st->cache.jpeg_size = 0;
    }
    st->cache.w = 0;
    st->cache.h = 0;
    st->prev_diff_valid = false;
}

static bool transform_swaps_axes(int32_t tr) {
    return tr == WL_OUTPUT_TRANSFORM_90 || tr == WL_OUTPUT_TRANSFORM_270 ||
           tr == WL_OUTPUT_TRANSFORM_FLIPPED_90 || tr == WL_OUTPUT_TRANSFORM_FLIPPED_270;
}

static void compute_logical_dims(const OutputEntry *e, uint32_t *lw_out, uint32_t *lh_out) {
    if (e->has_logical_size && e->logical_w > 0 && e->logical_h > 0) {
        *lw_out = e->logical_w;
        *lh_out = e->logical_h;
        return;
    }
    int32_t sc = e->scale > 0 ? e->scale : 1;
    uint32_t w = e->w > 0 ? (e->w + (uint32_t)sc - 1) / (uint32_t)sc : 0;
    uint32_t h = e->h > 0 ? (e->h + (uint32_t)sc - 1) / (uint32_t)sc : 0;
    if (transform_swaps_axes(e->transform)) {
        *lw_out = h;
        *lh_out = w;
    } else {
        *lw_out = w;
        *lh_out = h;
    }
}

static void sync_active_output(AppState *st) {
    if (st->active_output >= 0 && st->active_output < MAX_OUTPUTS &&
        st->outputs[st->active_output].in_use) {
        OutputEntry *e = &st->outputs[st->active_output];
        uint32_t lw = 0, lh = 0;
        compute_logical_dims(e, &lw, &lh);
        int32_t lx = e->has_logical_size ? e->logical_x : e->x;
        int32_t ly = e->has_logical_size ? e->logical_y : e->y;
        bool changed = (st->output != e->wl || st->out_w != e->w || st->out_h != e->h ||
                        st->logical_w != lw || st->logical_h != lh ||
                        st->logical_x != lx || st->logical_y != ly ||
                        st->out_x != e->x || st->out_y != e->y ||
                        st->out_scale != e->scale || st->out_transform != e->transform ||
                        strncmp(st->out_name, e->name, sizeof(st->out_name) - 1) != 0);
        st->output = e->wl;
        st->out_w = e->w;
        st->out_h = e->h;
        st->logical_w = lw > 0 ? lw : e->w;
        st->logical_h = lh > 0 ? lh : e->h;
        st->logical_x = lx;
        st->logical_y = ly;
        st->out_x = e->x;
        st->out_y = e->y;
        st->out_scale = e->scale > 0 ? e->scale : 1;
        st->out_transform = e->transform;
        snprintf(st->out_name, sizeof(st->out_name), "%s", e->name);
        if (changed) {
            st->geom_seq++;
            invalidate_jpeg_cache(st);
        }
        return;
    }
    st->output = NULL;
    st->active_output = -1;
    st->out_w = 0;
    st->out_h = 0;
    st->logical_w = 0;
    st->logical_h = 0;
    st->logical_x = 0;
    st->logical_y = 0;
    st->out_x = 0;
    st->out_y = 0;
    st->out_scale = 1;
    st->out_transform = 0;
    st->out_name[0] = '\0';
    st->geom_seq++;
    invalidate_jpeg_cache(st);
}

static void xdg_out_logical_pos(void *d, struct zxdg_output_v1 *xo, int32_t x, int32_t y) {
    (void)xo;
    OutputEntry *e = (OutputEntry *)d;
    AppState *st = e->app;
    if (e->logical_x != x || e->logical_y != y) {
        e->logical_x = x;
        e->logical_y = y;
        if (st->output == e->wl) sync_active_output(st);
    }
}
static void xdg_out_logical_size(void *d, struct zxdg_output_v1 *xo, int32_t w, int32_t h) {
    (void)xo;
    OutputEntry *e = (OutputEntry *)d;
    AppState *st = e->app;
    if (w > 0 && h > 0) {
        e->logical_w = (uint32_t)w;
        e->logical_h = (uint32_t)h;
        e->has_logical_size = true;
        if (st->output == e->wl) sync_active_output(st);
    }
}
static void xdg_out_done(void *d, struct zxdg_output_v1 *xo) { (void)d; (void)xo; }
static void xdg_out_name(void *d, struct zxdg_output_v1 *xo, const char *n) {
    (void)xo;
    OutputEntry *e = (OutputEntry *)d;
    AppState *st = e->app;
    if (n && strncmp(e->name, n, sizeof(e->name) - 1) != 0) {
        snprintf(e->name, sizeof(e->name), "%s", n);
        if (st->output == e->wl) sync_active_output(st);
    }
}
static void xdg_out_desc(void *d, struct zxdg_output_v1 *xo, const char *s) { (void)d; (void)xo; (void)s; }

static const struct zxdg_output_v1_listener xdg_output_listener = {
    .logical_position = xdg_out_logical_pos,
    .logical_size = xdg_out_logical_size,
    .done = xdg_out_done,
    .name = xdg_out_name,
    .description = xdg_out_desc,
};

static void bind_xdg_output(AppState *st, OutputEntry *e) {
    if (!st->xdg_out_mgr || !e->in_use || !e->wl || e->xdg) return;
    e->xdg = zxdg_output_manager_v1_get_xdg_output(st->xdg_out_mgr, e->wl);
    if (e->xdg) zxdg_output_v1_add_listener(e->xdg, &xdg_output_listener, e);
}

/* Reserve a slot before sending a press. Never emit input we cannot release. */
static bool track_held_code(uint32_t *arr, int *count, int cap, uint32_t code, bool down) {
    for (int i = 0; i < *count; i++) {
        if (arr[i] != code) continue;
        if (!down) arr[i] = arr[--(*count)];
        return true;
    }
    if (!down) return true;
    if (*count >= cap) return false;
    arr[(*count)++] = code;
    return true;
}

/* The default Wayland roundtrip has no timeout. Use one bounded dispatch
 * loop for bootstrap, output changes, input release, and screencopy. */
static bool wait_wayland(struct wl_display *display, const bool *done, const bool *failed) {
    const uint64_t deadline = now_ms() + 4000;
    for (;;) {
        if (wl_display_dispatch_pending(display) < 0 || (failed && *failed)) return false;
        if (*done) return true;
        uint64_t now = now_ms();
        if (g_stop_requested || now >= deadline) return false;
        if (wl_display_prepare_read(display) != 0) {
            if (errno != EAGAIN) return false;
            continue;
        }
        struct pollfd pfd = { .fd = wl_display_get_fd(display), .events = POLLIN };
        if (wl_display_flush(display) < 0) {
            if (errno != EAGAIN) {
                wl_display_cancel_read(display);
                return false;
            }
            pfd.events |= POLLOUT;
        }
        int rc = poll(&pfd, 1, (int)(deadline - now));
        if (rc > 0 && (pfd.revents & POLLIN)) {
            if (wl_display_read_events(display) < 0) return false;
        } else {
            bool retry = (rc < 0 && errno == EINTR) ||
                         (rc > 0 && (pfd.revents & POLLOUT) && !(pfd.revents & (POLLHUP | POLLERR)));
            wl_display_cancel_read(display);
            if (!retry) return false;
        }
    }
}

static void sync_done(void *data, struct wl_callback *callback, uint32_t serial) {
    (void)callback;
    (void)serial;
    *(bool *)data = true;
}

static bool sync_display(struct wl_display *display) {
    static const struct wl_callback_listener listener = { .done = sync_done };
    bool done = false;
    struct wl_callback *callback = wl_display_sync(display);
    if (!callback) return false;
    bool ok = wl_callback_add_listener(callback, &listener, &done) == 0 &&
              wait_wayland(display, &done, NULL);
    wl_callback_destroy(callback);
    return ok;
}

static bool flush_display(struct wl_display *display) {
    const uint64_t deadline = now_ms() + 1000;
    while (wl_display_flush(display) < 0) {
        if (errno != EAGAIN) return false;
        uint64_t now = now_ms();
        if (now >= deadline) return false;
        struct pollfd pfd = { .fd = wl_display_get_fd(display), .events = POLLOUT };
        if (poll(&pfd, 1, (int)(deadline - now)) <= 0 || !(pfd.revents & POLLOUT)) return false;
    }
    return true;
}

static bool release_all_inputs(AppState *st, int *btns_out, int *keys_out, bool sync) {
    int nb = st->n_held_btns;
    int nk = st->n_held_keys;
    uint32_t ts = (uint32_t)now_ms();
    bool flushed = false;
    if (st->vptr && nb > 0) {
        for (int i = 0; i < nb; i++) {
            zwlr_virtual_pointer_v1_button(st->vptr, ts, st->held_btns[i], WL_POINTER_BUTTON_STATE_RELEASED);
        }
        zwlr_virtual_pointer_v1_frame(st->vptr);
        flushed = true;
    }
    st->n_held_btns = 0;
    if (st->vkbd && nk > 0) {
        for (int i = 0; i < nk; i++) {
            zwp_virtual_keyboard_v1_key(st->vkbd, ts, st->held_keys[i], WL_KEYBOARD_KEY_STATE_RELEASED);
        }
        flushed = true;
    }
    st->n_held_keys = 0;
    if (st->vkbd && (st->held_mods_dep || st->held_mods_lat || st->held_mods_loc || st->held_mods_grp)) {
        zwp_virtual_keyboard_v1_modifiers(st->vkbd, 0, 0, 0, 0);
        flushed = true;
    }
    st->held_mods_dep = st->held_mods_lat = st->held_mods_loc = st->held_mods_grp = 0;
    bool ok = true;
    if (flushed && st->display) {
        /* Output replacement can run inside a registry callback. Never dispatch
         * nested events there; requests remain ordered before pointer destroy. */
        ok = sync && !g_stop_requested ? sync_display(st->display) : flush_display(st->display);
    }
    if (btns_out) *btns_out = nb;
    if (keys_out) *keys_out = nk;
    return ok;
}

static void rebind_virtual_pointer(AppState *st) {
    if (!st->vptr_mgr) return;
    if (st->vptr) {
        if (st->n_held_btns > 0) (void)release_all_inputs(st, NULL, NULL, false);
        zwlr_virtual_pointer_v1_destroy(st->vptr);
        st->vptr = NULL;
    }
    if (st->vptr_ver >= 2 && st->output) {
        st->vptr = zwlr_virtual_pointer_manager_v1_create_virtual_pointer_with_output(st->vptr_mgr, st->seat, st->output);
    } else {
        st->vptr = zwlr_virtual_pointer_manager_v1_create_virtual_pointer(st->vptr_mgr, st->seat);
    }
}

static int count_outputs(const AppState *st) {
    int n = 0;
    for (int i = 0; i < MAX_OUTPUTS; i++) {
        if (st->outputs[i].in_use) n++;
    }
    return n;
}

/* ---------- wl_output listener ---------- */
static void out_geometry(void *d, struct wl_output *o, int32_t x, int32_t y,
                         int32_t pw, int32_t ph, int32_t sub, const char *mk,
                         const char *md, int32_t tr) {
    (void)o; (void)pw; (void)ph; (void)sub; (void)mk; (void)md;
    OutputEntry *e = (OutputEntry *)d;
    AppState *st = e->app;
    if (e->x != x || e->y != y || e->transform != tr) {
        e->x = x;
        e->y = y;
        e->transform = tr;
        if (st->output == e->wl) sync_active_output(st);
    }
}
static void out_mode(void *d, struct wl_output *o, uint32_t flags,
                     int32_t w, int32_t h, int32_t refresh) {
    (void)o; (void)refresh;
    OutputEntry *e = (OutputEntry *)d;
    AppState *st = e->app;
    if ((flags & WL_OUTPUT_MODE_CURRENT) && w > 0 && h > 0) {
        if (e->w != (uint32_t)w || e->h != (uint32_t)h) {
            e->w = (uint32_t)w;
            e->h = (uint32_t)h;
            if (st->output == e->wl) sync_active_output(st);
        }
    }
}
static void out_done(void *d, struct wl_output *o) { (void)d; (void)o; }
static void out_scale(void *d, struct wl_output *o, int32_t f) {
    (void)o;
    OutputEntry *e = (OutputEntry *)d;
    AppState *st = e->app;
    if (f > 0 && e->scale != f) {
        e->scale = f;
        if (st->output == e->wl) sync_active_output(st);
    }
}
static void out_name(void *d, struct wl_output *o, const char *n) {
    (void)o;
    OutputEntry *e = (OutputEntry *)d;
    AppState *st = e->app;
    if (n && strncmp(e->name, n, sizeof(e->name) - 1) != 0) {
        snprintf(e->name, sizeof(e->name), "%s", n);
        if (st->output == e->wl) sync_active_output(st);
    }
}
static void out_desc(void *d, struct wl_output *o, const char *s) { (void)d; (void)o; (void)s; }

static void poll_wayland_events(AppState *st) {
    if (!st->display) return;
    wl_display_dispatch_pending(st->display);
    if (wl_display_prepare_read(st->display) == 0) {
        struct pollfd pfd = { .fd = wl_display_get_fd(st->display), .events = POLLIN, .revents = 0 };
        if (poll(&pfd, 1, 0) > 0 && (pfd.revents & POLLIN)) {
            wl_display_read_events(st->display);
            wl_display_dispatch_pending(st->display);
        } else {
            wl_display_cancel_read(st->display);
        }
    }
}

static const struct wl_output_listener output_listener = {
    .geometry = out_geometry,
    .mode = out_mode,
    .done = out_done,
    .scale = out_scale,
    .name = out_name,
    .description = out_desc,
};

/* ---------- wl_registry listener ---------- */
static void reg_global(void *d, struct wl_registry *reg, uint32_t id,
                       const char *iface, uint32_t ver) {
    AppState *st = (AppState *)d;
    if (strcmp(iface, wl_shm_interface.name) == 0 && !st->shm) {
        st->shm = wl_registry_bind(reg, id, &wl_shm_interface, 1);
    } else if (strcmp(iface, wl_seat_interface.name) == 0 && !st->seat) {
        st->seat = wl_registry_bind(reg, id, &wl_seat_interface, 1);
    } else if (strcmp(iface, wl_output_interface.name) == 0) {
        int slot = -1;
        for (int i = 0; i < MAX_OUTPUTS; i++) {
            if (!st->outputs[i].in_use) { slot = i; break; }
        }
        if (slot >= 0) {
            uint32_t v = ver < 4 ? ver : 4;
            OutputEntry *e = &st->outputs[slot];
            memset(e, 0, sizeof(*e));
            e->app = st;
            e->reg_id = id;
            e->scale = 1;
            e->in_use = true;
            e->wl = wl_registry_bind(reg, id, &wl_output_interface, v);
            wl_output_add_listener(e->wl, &output_listener, e);
            bind_xdg_output(st, e);
            if (st->active_output < 0) {
                st->active_output = slot;
                sync_active_output(st);
                if (st->vptr) rebind_virtual_pointer(st);
            }
        }
    } else if (strcmp(iface, zxdg_output_manager_v1_interface.name) == 0 && !st->xdg_out_mgr) {
        uint32_t v = ver < 3 ? ver : 3;
        st->xdg_out_mgr = wl_registry_bind(reg, id, &zxdg_output_manager_v1_interface, v);
        for (int i = 0; i < MAX_OUTPUTS; i++) {
            bind_xdg_output(st, &st->outputs[i]);
        }
    } else if (strcmp(iface, zwlr_screencopy_manager_v1_interface.name) == 0 && !st->screencopy_mgr) {
        uint32_t v = ver < 3 ? ver : 3;
        st->screencopy_ver = v;
        st->screencopy_mgr = wl_registry_bind(reg, id, &zwlr_screencopy_manager_v1_interface, v);
    } else if (strcmp(iface, zwlr_virtual_pointer_manager_v1_interface.name) == 0 && !st->vptr_mgr) {
        uint32_t v = ver < 2 ? ver : 2;
        st->vptr_ver = v;
        st->vptr_mgr = wl_registry_bind(reg, id, &zwlr_virtual_pointer_manager_v1_interface, v);
    } else if (strcmp(iface, zwp_virtual_keyboard_manager_v1_interface.name) == 0 && !st->vkbd_mgr) {
        st->vkbd_mgr = wl_registry_bind(reg, id, &zwp_virtual_keyboard_manager_v1_interface, 1);
    }
}
static void reg_remove(void *d, struct wl_registry *reg, uint32_t id) {
    (void)reg;
    AppState *st = (AppState *)d;
    for (int i = 0; i < MAX_OUTPUTS; i++) {
        if (st->outputs[i].in_use && st->outputs[i].reg_id == id) {
            bool was_active = (st->active_output == i);
            if (st->outputs[i].xdg) zxdg_output_v1_destroy(st->outputs[i].xdg);
            if (st->outputs[i].wl) wl_output_destroy(st->outputs[i].wl);
            memset(&st->outputs[i], 0, sizeof(st->outputs[i]));
            if (was_active) {
                st->active_output = -1;
                for (int j = 0; j < MAX_OUTPUTS; j++) {
                    if (st->outputs[j].in_use) { st->active_output = j; break; }
                }
                sync_active_output(st);
                rebind_virtual_pointer(st);
            }
            return;
        }
    }
}
static const struct wl_registry_listener reg_listener = {
    .global = reg_global,
    .global_remove = reg_remove,
};

/* ---------- SHM buffer management ---------- */
static void free_shm_buffer(AppState *st) {
    if (st->shm_buf) { wl_buffer_destroy(st->shm_buf); st->shm_buf = NULL; }
    if (st->shm_pool) { wl_shm_pool_destroy(st->shm_pool); st->shm_pool = NULL; }
    if (st->shm_data && st->shm_data != MAP_FAILED) {
        munmap(st->shm_data, st->shm_size);
        st->shm_data = NULL;
    }
    if (st->shm_fd >= 0) { close(st->shm_fd); st->shm_fd = -1; }
    st->shm_size = 0;
    st->buf_w = st->buf_h = st->buf_stride = st->buf_format = 0;
}

static bool ensure_shm_buffer(AppState *st, uint32_t w, uint32_t h, uint32_t stride, uint32_t fmt) {
    if (st->shm_buf && st->buf_w == w && st->buf_h == h &&
        st->buf_stride == stride && st->buf_format == fmt) {
        return true;
    }
    if (w == 0 || h == 0 || stride < w * 4) return false;
    if ((size_t)h > SIZE_MAX / (size_t)stride) return false;
    size_t sz = (size_t)stride * (size_t)h;
    if (sz > (size_t)INT32_MAX) return false;

    free_shm_buffer(st);
    int fd = memfd_create("seatbox-shm", MFD_CLOEXEC);
    if (fd < 0) return false;
    if (ftruncate(fd, (off_t)sz) < 0) { close(fd); return false; }
    void *data = mmap(NULL, sz, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
    if (data == MAP_FAILED) { close(fd); return false; }
    struct wl_shm_pool *pool = wl_shm_create_pool(st->shm, fd, (int32_t)sz);
    struct wl_buffer *buf = pool ? wl_shm_pool_create_buffer(pool, 0, (int32_t)w, (int32_t)h, (int32_t)stride, fmt) : NULL;
    if (!buf) {
        if (pool) wl_shm_pool_destroy(pool);
        munmap(data, sz);
        close(fd);
        return false;
    }
    st->shm_fd = fd;
    st->shm_data = data;
    st->shm_size = sz;
    st->shm_pool = pool;
    st->shm_buf = buf;
    st->buf_w = w;
    st->buf_h = h;
    st->buf_stride = stride;
    st->buf_format = fmt;
    return true;
}

static bool shm_format_to_tjpf(uint32_t fmt, int *tj_pf, bool *is_bgrx) {
    switch (fmt) {
        case WL_SHM_FORMAT_XRGB8888:
        case WL_SHM_FORMAT_ARGB8888:
            *tj_pf = TJPF_BGRX;
            *is_bgrx = true;
            return true;
        case WL_SHM_FORMAT_XBGR8888:
        case WL_SHM_FORMAT_ABGR8888:
            *tj_pf = TJPF_RGBX;
            *is_bgrx = false;
            return true;
        default:
            return false;
    }
}

/* ---------- Screencopy frame listener ---------- */
static void sc_buffer(void *d, struct zwlr_screencopy_frame_v1 *frame,
                      uint32_t format, uint32_t w, uint32_t h, uint32_t stride) {
    AppState *st = (AppState *)d;
    st->cap_format = format;
    st->cap_w = w;
    st->cap_h = h;
    st->cap_stride = stride;
    if (st->screencopy_ver < 3) {
        if (ensure_shm_buffer(st, w, h, stride, format)) {
            zwlr_screencopy_frame_v1_copy(frame, st->shm_buf);
            st->cap_pending_copy = true;
        } else {
            st->cap_failed = true;
        }
    }
}
static void sc_flags(void *d, struct zwlr_screencopy_frame_v1 *frame, uint32_t flags) {
    (void)frame;
    ((AppState *)d)->cap_flags = flags;
}
static void sc_ready(void *d, struct zwlr_screencopy_frame_v1 *frame,
                     uint32_t tv_sec_hi, uint32_t tv_sec_lo, uint32_t tv_nsec) {
    (void)frame; (void)tv_sec_hi; (void)tv_sec_lo; (void)tv_nsec;
    ((AppState *)d)->cap_done = true;
}
static void sc_failed(void *d, struct zwlr_screencopy_frame_v1 *frame) {
    (void)frame;
    ((AppState *)d)->cap_failed = true;
}
static void sc_damage(void *d, struct zwlr_screencopy_frame_v1 *frame,
                      uint32_t x, uint32_t y, uint32_t w, uint32_t h) {
    (void)d; (void)frame; (void)x; (void)y; (void)w; (void)h;
}
static void sc_linux_dmabuf(void *d, struct zwlr_screencopy_frame_v1 *frame,
                            uint32_t format, uint32_t w, uint32_t h) {
    (void)d; (void)frame; (void)format; (void)w; (void)h;
}
static void sc_buffer_done(void *d, struct zwlr_screencopy_frame_v1 *frame) {
    AppState *st = (AppState *)d;
    if (!st->cap_pending_copy && st->cap_w > 0 && st->cap_h > 0) {
        if (ensure_shm_buffer(st, st->cap_w, st->cap_h, st->cap_stride, st->cap_format)) {
            zwlr_screencopy_frame_v1_copy(frame, st->shm_buf);
            st->cap_pending_copy = true;
        } else {
            st->cap_failed = true;
        }
    }
}

static const struct zwlr_screencopy_frame_v1_listener sc_listener = {
    .buffer = sc_buffer,
    .flags = sc_flags,
    .ready = sc_ready,
    .failed = sc_failed,
    .damage = sc_damage,
    .linux_dmabuf = sc_linux_dmabuf,
    .buffer_done = sc_buffer_done,
};

/* ---------- Virtual keyboard keymap setup ---------- */
static bool setup_virtual_keyboard(AppState *st) {
    if (!st->vkbd_mgr || !st->seat) return false;
    st->vkbd = zwp_virtual_keyboard_manager_v1_create_virtual_keyboard(st->vkbd_mgr, st->seat);
    if (!st->vkbd) return false;

    struct xkb_context *ctx = xkb_context_new(XKB_CONTEXT_NO_FLAGS);
    if (!ctx) return false;
    struct xkb_rule_names names = {
        .rules = NULL, .model = NULL, .layout = "us", .variant = NULL, .options = NULL
    };
    struct xkb_keymap *km = xkb_keymap_new_from_names(ctx, &names, XKB_KEYMAP_COMPILE_NO_FLAGS);
    if (!km) { xkb_context_unref(ctx); return false; }
    char *str = xkb_keymap_get_as_string(km, XKB_KEYMAP_FORMAT_TEXT_V1);
    bool ok = false;
    if (str) {
        size_t len = strlen(str) + 1;
        int fd = memfd_create("seatbox-keymap", MFD_CLOEXEC);
        if (fd >= 0) {
            if (ftruncate(fd, (off_t)len) == 0 && write(fd, str, len) == (ssize_t)len) {
                lseek(fd, 0, SEEK_SET);
                zwp_virtual_keyboard_v1_keymap(st->vkbd, WL_KEYBOARD_KEYMAP_FORMAT_XKB_V1, fd, (uint32_t)len);
                ok = true;
            }
            close(fd);
        }
        free(str);
    }
    xkb_keymap_unref(km);
    xkb_context_unref(ctx);
    return ok;
}

/* ---------- Cursor compositing (high-contrast cyan/white crosshair + ring) ---------- */
static void composite_cursor(uint8_t *buf, uint32_t w, uint32_t h, int cx, int cy, bool is_bgrx) {
    if (cx < 0 || cy < 0 || (uint32_t)cx >= w || (uint32_t)cy >= h) return;
    int r_outer = 10, r_inner = 7;
    for (int dy = -r_outer; dy <= r_outer; dy++) {
        int py = cy + dy;
        if (py < 0 || (uint32_t)py >= h) continue;
        for (int dx = -r_outer; dx <= r_outer; dx++) {
            int px = cx + dx;
            if (px < 0 || (uint32_t)px >= w) continue;
            int d2 = dx * dx + dy * dy;
            bool on_ring = (d2 <= r_outer * r_outer && d2 >= r_inner * r_inner);
            bool on_cross = ((abs(dx) <= 1 && abs(dy) <= 5) || (abs(dy) <= 1 && abs(dx) <= 5));
            if (!on_ring && !on_cross) continue;
            uint8_t *p = buf + ((size_t)py * w + (size_t)px) * 4;
            uint8_t R = on_cross ? 255 : 0;
            uint8_t G = 255;
            uint8_t B = on_cross ? 64 : 255;
            if (is_bgrx) { p[0] = B; p[1] = G; p[2] = R; p[3] = 255; }
            else         { p[0] = R; p[1] = G; p[2] = B; p[3] = 255; }
        }
    }
}

/* ---------- Full-frame 64-bit FNV-1a hash ---------- */
static uint64_t fast_frame_hash(const uint8_t *buf, size_t nbytes) {
    uint64_t h = 14695981039346656037ULL;
    size_t i = 0;
    for (; i + 8 <= nbytes; i += 8) {
        uint64_t v;
        memcpy(&v, buf + i, 8);
        h ^= v;
        h *= 1099511628211ULL;
    }
    if (i < nbytes) {
        uint64_t tail = 0;
        memcpy(&tail, buf + i, nbytes - i);
        h ^= tail;
        h *= 1099511628211ULL;
    }
    return h;
}

/* Escape arbitrary bytes into a JSON string body (without surrounding quotes).
 * Always NUL-terminates dst when dst_cap > 0. */
static void json_escape_str(const char *src, char *dst, size_t dst_cap) {
    if (dst_cap == 0) return;
    size_t o = 0;
    if (!src) {
        dst[0] = '\0';
        return;
    }
    for (const unsigned char *p = (const unsigned char *)src; *p != '\0'; p++) {
        unsigned char c = *p;
        const char *esc = NULL;
        char ubuf[7];
        switch (c) {
            case '"':  esc = "\\\""; break;
            case '\\': esc = "\\\\"; break;
            case '\b': esc = "\\b";  break;
            case '\f': esc = "\\f";  break;
            case '\n': esc = "\\n";  break;
            case '\r': esc = "\\r";  break;
            case '\t': esc = "\\t";  break;
            default:
                if (c < 0x20) {
                    snprintf(ubuf, sizeof(ubuf), "\\u%04x", (unsigned int)c);
                    esc = ubuf;
                }
                break;
        }
        if (esc) {
            size_t elen = strlen(esc);
            if (o + elen >= dst_cap) break;
            memcpy(dst + o, esc, elen);
            o += elen;
        } else {
            if (o + 1 >= dst_cap) break;
            dst[o++] = (char)c;
        }
    }
    dst[o] = '\0';
}

static void reply_error(const char *msg) {
    char esc[256];
    json_escape_str(msg, esc, sizeof(esc));
    printf("{\"ok\":false,\"error\":\"%s\"}\n", esc);
    fflush(stdout);
}

static bool ensure_work_buf(AppState *st, size_t need) {
    if (need <= st->work_buf_cap) return true;
    uint8_t *nb = (uint8_t *)realloc(st->work_buf, need);
    if (!nb) return false;
    st->work_buf = nb;
    st->work_buf_cap = need;
    return true;
}

static bool ensure_rot_buf(AppState *st, size_t need) {
    if (need <= st->rot_buf_cap) return true;
    uint8_t *nb = (uint8_t *)realloc(st->rot_buf, need);
    if (!nb) return false;
    st->rot_buf = nb;
    st->rot_buf_cap = need;
    return true;
}

static bool ensure_prev_diff_buf(AppState *st, size_t need) {
    if (need <= st->prev_diff_cap) return true;
    uint8_t *nb = (uint8_t *)realloc(st->prev_diff_pixels, need);
    if (!nb) return false;
    st->prev_diff_pixels = nb;
    st->prev_diff_cap = need;
    return true;
}

/* Convert raw wl_output buffer into upright visual orientation for transforms 1..7.
 * Zero-copy fast path for WL_OUTPUT_TRANSFORM_NORMAL (0). */
static bool prepare_upright_frame(AppState *st, const uint8_t **src_out,
                                  uint32_t *w_out, uint32_t *h_out,
                                  uint32_t *stride_out, bool *y_inv_out) {
    uint32_t bw = st->buf_w;
    uint32_t bh = st->buf_h;
    uint32_t bstride = st->buf_stride;
    bool raw_y_inv = (st->cap_flags & ZWLR_SCREENCOPY_FRAME_V1_FLAGS_Y_INVERT) != 0;
    int32_t tr = st->out_transform;

    if (tr == WL_OUTPUT_TRANSFORM_NORMAL) {
        *src_out = (const uint8_t *)st->shm_data;
        *w_out = bw;
        *h_out = bh;
        *stride_out = bstride;
        *y_inv_out = raw_y_inv;
        return true;
    }
    if (tr < 0 || tr > WL_OUTPUT_TRANSFORM_FLIPPED_270) {
        reply_error("unsupported_transform");
        return false;
    }

    uint32_t uw = transform_swaps_axes(tr) ? bh : bw;
    uint32_t uh = transform_swaps_axes(tr) ? bw : bh;
    if ((size_t)uh > SIZE_MAX / ((size_t)uw * 4)) {
        reply_error("oom");
        return false;
    }
    size_t rneed = (size_t)uw * (size_t)uh * 4;
    if (!ensure_rot_buf(st, rneed)) {
        reply_error("oom");
        return false;
    }

    const uint8_t *raw = (const uint8_t *)st->shm_data;
    uint32_t *dst = (uint32_t *)st->rot_buf;
    for (uint32_t uy = 0; uy < uh; uy++) {
        uint32_t *drow = dst + (size_t)uy * uw;
        for (uint32_t ux = 0; ux < uw; ux++) {
            uint32_t bx = 0, by = 0;
            switch (tr) {
                case WL_OUTPUT_TRANSFORM_90:
                    bx = uy;
                    by = bh - 1 - ux;
                    break;
                case WL_OUTPUT_TRANSFORM_180:
                    bx = bw - 1 - ux;
                    by = bh - 1 - uy;
                    break;
                case WL_OUTPUT_TRANSFORM_270:
                    bx = bw - 1 - uy;
                    by = ux;
                    break;
                case WL_OUTPUT_TRANSFORM_FLIPPED:
                    bx = bw - 1 - ux;
                    by = uy;
                    break;
                case WL_OUTPUT_TRANSFORM_FLIPPED_90:
                    bx = uy;
                    by = ux;
                    break;
                case WL_OUTPUT_TRANSFORM_FLIPPED_180:
                    bx = ux;
                    by = bh - 1 - uy;
                    break;
                case WL_OUTPUT_TRANSFORM_FLIPPED_270:
                    bx = bw - 1 - uy;
                    by = bh - 1 - ux;
                    break;
                default:
                    bx = ux;
                    by = uy;
                    break;
            }
            uint32_t ry = raw_y_inv ? (bh - 1 - by) : by;
            const uint32_t *srow = (const uint32_t *)(raw + (size_t)ry * bstride);
            drow[ux] = srow[bx];
        }
    }

    *src_out = st->rot_buf;
    *w_out = uw;
    *h_out = uh;
    *stride_out = uw * 4;
    *y_inv_out = false;
    return true;
}

static bool capture_shm_frame(AppState *st, int overlay_cursor, uint64_t *cap_epoch_out,
                              uint64_t *t0_out, uint64_t *t1_out, int *tj_pf_out, bool *is_bgrx_out) {
    if (!st->screencopy_mgr || !st->output) {
        reply_error("no_screencopy");
        return false;
    }
    if (!st->tj) {
        reply_error("no_turbojpeg");
        return false;
    }
    *t0_out = now_us();
    *cap_epoch_out = epoch_ms();
    st->cap_done = false;
    st->cap_failed = false;
    st->cap_pending_copy = false;
    st->cap_flags = 0;

    struct zwlr_screencopy_frame_v1 *frame =
        zwlr_screencopy_manager_v1_capture_output(st->screencopy_mgr, overlay_cursor ? 1 : 0, st->output);
    if (!frame) {
        reply_error("capture_failed");
        return false;
    }
    zwlr_screencopy_frame_v1_add_listener(frame, &sc_listener, st);

    if (!wait_wayland(st->display, &st->cap_done, &st->cap_failed)) {
        st->cap_failed = true;
    }
    zwlr_screencopy_frame_v1_destroy(frame);
    *t1_out = now_us();

    if (st->cap_failed || !st->cap_done || !st->shm_data) {
        reply_error("capture_failed");
        return false;
    }
    if (!shm_format_to_tjpf(st->buf_format, tj_pf_out, is_bgrx_out)) {
        reply_error("unsupported_shm_format");
        return false;
    }
    return true;
}

static bool compress_with_cache(AppState *st, uint32_t dw, uint32_t dh, int rx, int ry,
                                bool is_region, int tj_pf, int quality, size_t need, uint64_t fhash) {
    /* O(1) hash pre-filter before exact memcmp so changed frames skip full-buffer compare. */
    JpegCache *c = &st->cache;
    bool reuse = c->jpeg && c->pixels && c->fhash == fhash && c->w == dw && c->h == dh &&
        c->rx == rx && c->ry == ry && c->is_region == is_region &&
        c->format == tj_pf && c->quality == quality &&
        memcmp(st->work_buf, c->pixels, need) == 0;
    if (reuse) return true;

    unsigned char *jpeg = NULL;
    unsigned long size = 0;
    int rc = tjCompress2(st->tj, st->work_buf, (int)dw, 0, (int)dh, tj_pf,
                         &jpeg, &size, TJSAMP_420, quality, TJFLAG_FASTDCT);
    if (rc != 0 || !jpeg) {
        if (jpeg) tjFree(jpeg);
        reply_error("jpeg_failed");
        return false;
    }
    if (c->jpeg) tjFree(c->jpeg);
    c->jpeg = jpeg;
    c->jpeg_size = size;
    c->fhash = fhash;
    c->w = dw;
    c->h = dh;
    c->rx = rx;
    c->ry = ry;
    c->is_region = is_region;
    c->format = tj_pf;
    c->quality = quality;

    uint8_t *pixels = st->work_buf;
    size_t capacity = st->work_buf_cap;
    st->work_buf = c->pixels;
    st->work_buf_cap = c->pixels_cap;
    c->pixels = pixels;
    c->pixels_cap = capacity;
    return true;
}

static inline uint32_t avg_px(uint32_t a, uint32_t b) {
    return (((a ^ b) >> 1) & 0x7f7f7f7fU) + (a & b);
}

static void downscale_2to1(const uint8_t *src, uint32_t sh, uint32_t stride,
                           uint32_t *dst, uint32_t dw, uint32_t dh, bool y_inv) {
    for (uint32_t oy = 0; oy < dh; oy++) {
        uint32_t y0 = oy * 2;
        uint32_t y1 = y0 + 1;
        if (y_inv) { y0 = sh - 1 - y0; y1 = sh - 1 - y1; }
        const uint32_t *r0 = (const uint32_t *)(src + (size_t)y0 * stride);
        const uint32_t *r1 = (const uint32_t *)(src + (size_t)y1 * stride);
        uint32_t *drow = dst + (size_t)oy * dw;
        for (uint32_t ox = 0; ox < dw; ox++) {
            uint32_t ix = ox * 2;
            uint32_t top = avg_px(r0[ix], r0[ix + 1]);
            uint32_t bot = avg_px(r1[ix], r1[ix + 1]);
            drow[ox] = avg_px(top, bot);
        }
    }
}

/* Fast 3:2 SWAR downscaler using an overlapping 2x2 box approximation (1-2-1-like
 * center-weighted SWAR averages rather than exact 4/9+2/9+2/9+1/9 area weights).
 * Trades exact 3:2 box-filter coefficients for branchless bit-shift speed (~0.7ms at 1080p). */
static void downscale_3to2(const uint8_t *src, uint32_t sh, uint32_t stride,
                           uint32_t *dst, uint32_t dw, uint32_t dh, bool y_inv) {
    for (uint32_t oy = 0; oy < dh; oy += 2) {
        uint32_t y0 = (oy >> 1) * 3;
        uint32_t y1 = y0 + 1;
        uint32_t y2 = y0 + 2;
        if (y_inv) { y0 = sh - 1 - y0; y1 = sh - 1 - y1; y2 = sh - 1 - y2; }
        const uint32_t *r0 = (const uint32_t *)(src + (size_t)y0 * stride);
        const uint32_t *r1 = (const uint32_t *)(src + (size_t)y1 * stride);
        const uint32_t *r2 = (const uint32_t *)(src + (size_t)y2 * stride);
        uint32_t *d0 = dst + (size_t)oy * dw;
        uint32_t *d1 = d0 + dw;
        for (uint32_t ox = 0; ox < dw; ox += 2) {
            uint32_t ix = (ox >> 1) * 3;
            uint32_t t0 = avg_px(r0[ix], r0[ix + 1]);
            uint32_t t1 = avg_px(r0[ix + 1], r0[ix + 2]);
            uint32_t m0 = avg_px(r1[ix], r1[ix + 1]);
            uint32_t m1 = avg_px(r1[ix + 1], r1[ix + 2]);
            uint32_t n0 = avg_px(r2[ix], r2[ix + 1]);
            uint32_t n1 = avg_px(r2[ix + 1], r2[ix + 2]);
            d0[ox]     = avg_px(t0, m0);
            d0[ox + 1] = avg_px(t1, m1);
            d1[ox]     = avg_px(m0, n0);
            d1[ox + 1] = avg_px(m1, n1);
        }
    }
}

static void free_raw_shm(AppState *st) {
    if (st->raw_shm_data && st->raw_shm_data != MAP_FAILED) {
        munmap(st->raw_shm_data, st->raw_shm_cap);
        st->raw_shm_data = NULL;
    }
    if (st->raw_shm_fd >= 0) {
        close(st->raw_shm_fd);
        st->raw_shm_fd = -1;
    }
    st->raw_shm_cap = 0;
    if (st->raw_shm_name[0] != '\0') {
        shm_unlink(st->raw_shm_name);
        st->raw_shm_name[0] = '\0';
    }
    g_raw_shm_name[0] = '\0';
}

static inline bool mul_overflow_size(size_t a, size_t b, size_t *out) {
    return __builtin_mul_overflow(a, b, out);
}

static bool allocate_shm_fd(int fd, size_t need) {
    int rc = posix_fallocate(fd, 0, (off_t)need);
    if (rc == 0) return true;
    if (rc == EOPNOTSUPP || rc == EINVAL) {
        return ftruncate(fd, (off_t)need) == 0;
    }
    return false;
}

static bool ensure_raw_shm(AppState *st, size_t need) {
    if (need == 0 || need > (size_t)INT32_MAX) return false;
    if (st->raw_shm_data && st->raw_shm_data != MAP_FAILED && need <= st->raw_shm_cap) {
        return true;
    }
    if (st->raw_shm_fd >= 0) {
        if (st->raw_shm_data && st->raw_shm_data != MAP_FAILED) {
            munmap(st->raw_shm_data, st->raw_shm_cap);
            st->raw_shm_data = NULL;
        }
        st->raw_shm_cap = 0;
        if (!allocate_shm_fd(st->raw_shm_fd, need)) {
            free_raw_shm(st);
            return false;
        }
        void *data = mmap(NULL, need, PROT_READ | PROT_WRITE, MAP_SHARED, st->raw_shm_fd, 0);
        if (data == MAP_FAILED) {
            free_raw_shm(st);
            return false;
        }
        st->raw_shm_data = data;
        st->raw_shm_cap = need;
        return true;
    }

    snprintf(st->raw_shm_name, sizeof(st->raw_shm_name), "/seatbox-raw-%ld", (long)getpid());
    (void)shm_unlink(st->raw_shm_name);
    int fd = shm_open(st->raw_shm_name, O_CREAT | O_EXCL | O_RDWR, 0600);
    if (fd < 0) {
        st->raw_shm_name[0] = '\0';
        return false;
    }
    (void)fcntl(fd, F_SETFD, FD_CLOEXEC);
    snprintf(g_raw_shm_name, sizeof(g_raw_shm_name), "%s", st->raw_shm_name);
    if (!allocate_shm_fd(fd, need)) {
        close(fd);
        shm_unlink(st->raw_shm_name);
        st->raw_shm_name[0] = '\0';
        g_raw_shm_name[0] = '\0';
        return false;
    }
    void *data = mmap(NULL, need, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
    if (data == MAP_FAILED) {
        close(fd);
        shm_unlink(st->raw_shm_name);
        st->raw_shm_name[0] = '\0';
        g_raw_shm_name[0] = '\0';
        return false;
    }
    st->raw_shm_fd = fd;
    st->raw_shm_data = data;
    st->raw_shm_cap = need;
    return true;
}

static void pack_xrgb_to_rgb24(const uint8_t *src, uint32_t sh, uint32_t stride,
                               uint8_t *dst, uint32_t w, uint32_t h,
                               bool y_inv, bool is_bgrx) {
    for (uint32_t y = 0; y < h; y++) {
        uint32_t sy = y_inv ? (sh - 1 - y) : y;
        const uint8_t *srow = src + (size_t)sy * stride;
        uint8_t *drow = dst + (size_t)y * (size_t)w * 3;
        if (is_bgrx) {
            for (uint32_t x = 0; x < w; x++) {
                const uint8_t *p = srow + (size_t)x * 4;
                drow[0] = p[2];
                drow[1] = p[1];
                drow[2] = p[0];
                drow += 3;
            }
        } else {
            for (uint32_t x = 0; x < w; x++) {
                const uint8_t *p = srow + (size_t)x * 4;
                drow[0] = p[0];
                drow[1] = p[1];
                drow[2] = p[2];
                drow += 3;
            }
        }
    }
}

/* ---------- Zero-Copy POSIX SHM Raw RGB24 Capture (CAP_RAW) ---------- */
static void handle_capture_raw(AppState *st, double scale, int overlay_cursor) {
    if (!isfinite(scale) || scale <= 0.05 || scale > 1.0) scale = 1.0;

    uint64_t t0 = 0, t1 = 0, cap_epoch = 0;
    int tj_pf = 0;
    bool is_bgrx = false;
    if (!capture_shm_frame(st, overlay_cursor, &cap_epoch, &t0, &t1, &tj_pf, &is_bgrx)) return;

    const uint8_t *src = NULL;
    uint32_t sw = 0, sh = 0, stride = 0;
    bool y_inv = false;
    if (!prepare_upright_frame(st, &src, &sw, &sh, &stride, &y_inv)) return;

    uint32_t lw = st->logical_w > 0 ? st->logical_w : (st->out_w > 0 ? st->out_w : sw);
    uint32_t lh = st->logical_h > 0 ? st->logical_h : (st->out_h > 0 ? st->out_h : sh);

    uint32_t dw = (uint32_t)(sw * scale + 0.5);
    uint32_t dh = (uint32_t)(sh * scale + 0.5);
    if (dw < 16) dw = 16;
    if (dh < 16) dh = 16;

    size_t row_rgb = 0, rgb_bytes = 0;
    if (mul_overflow_size((size_t)dw, 3, &row_rgb) || mul_overflow_size(row_rgb, (size_t)dh, &rgb_bytes)) {
        reply_error("oom");
        return;
    }
    if (!ensure_raw_shm(st, rgb_bytes)) {
        reply_error("shm_alloc_failed");
        return;
    }

    if (dw == sw && dh == sh) {
        pack_xrgb_to_rgb24(src, sh, stride, (uint8_t *)st->raw_shm_data, dw, dh, y_inv, is_bgrx);
    } else {
        size_t row_rgba = 0, work_need = 0;
        if (mul_overflow_size((size_t)dw, 4, &row_rgba) || mul_overflow_size(row_rgba, (size_t)dh, &work_need)) {
            reply_error("oom");
            return;
        }
        if (!ensure_work_buf(st, work_need)) {
            reply_error("oom");
            return;
        }
        uint32_t *dst32 = (uint32_t *)st->work_buf;
        if ((uint64_t)sw * 2 == (uint64_t)dw * 3 && (uint64_t)sh * 2 == (uint64_t)dh * 3 &&
            (dw & 1) == 0 && (dh & 1) == 0) {
            downscale_3to2(src, sh, stride, dst32, dw, dh, y_inv);
        } else if ((uint64_t)sw == (uint64_t)dw * 2 && (uint64_t)sh == (uint64_t)dh * 2) {
            downscale_2to1(src, sh, stride, dst32, dw, dh, y_inv);
        } else {
            uint64_t x_step = ((uint64_t)sw << 16) / dw;
            uint64_t y_step = ((uint64_t)sh << 16) / dh;
            for (uint32_t y = 0; y < dh; y++) {
                uint32_t sy = (uint32_t)((y * y_step) >> 16);
                if (sy >= sh) sy = sh - 1;
                if (y_inv) sy = sh - 1 - sy;
                const uint32_t *srow = (const uint32_t *)(src + (size_t)sy * stride);
                uint32_t *drow = dst32 + (size_t)y * dw;
                uint64_t sx_fp = 0;
                for (uint32_t x = 0; x < dw; x++) {
                    drow[x] = srow[sx_fp >> 16];
                    sx_fp += x_step;
                }
            }
        }
        pack_xrgb_to_rgb24(st->work_buf, dh, dw * 4, (uint8_t *)st->raw_shm_data, dw, dh, false, is_bgrx);
    }

    uint64_t t2 = now_us();
    char out_esc[256];
    json_escape_str(st->out_name, out_esc, sizeof(out_esc));
    printf("{\"ok\":true,\"shm\":\"%s\",\"w\":%u,\"h\":%u,\"bytes\":%zu,\"ts_ms\":%" PRIu64 ","
           "\"src_w\":%u,\"src_h\":%u,\"out_w\":%u,\"out_h\":%u,"
           "\"logical_w\":%u,\"logical_h\":%u,\"logical_x\":%d,\"logical_y\":%d,"
           "\"buf_w\":%u,\"buf_h\":%u,\"scale\":%d,\"transform\":%d,\"output\":\"%s\",\"geom_seq\":%" PRIu64 ","
           "\"cap_ms\":%.2f,\"conv_ms\":%.2f}\n",
           st->raw_shm_name, dw, dh, rgb_bytes, cap_epoch,
           sw, sh, st->out_w, st->out_h,
           lw, lh, st->logical_x, st->logical_y,
           st->buf_w, st->buf_h, st->out_scale, st->out_transform, out_esc, st->geom_seq,
           (t1 - t0) / 1000.0, (t2 - t1) / 1000.0);
    fflush(stdout);
}

/* ---------- Capture + Downscale + Composite + TurboJPEG ---------- */
static void handle_capture(AppState *st, double scale, int quality, int cur_x, int cur_y, int overlay_cursor) {
    if (!isfinite(scale) || scale <= 0.05 || scale > 1.0) scale = 0.6667;
    if (quality < 10 || quality > 100) quality = 75;

    uint64_t t0 = 0, t1 = 0, cap_epoch = 0;
    int tj_pf = 0;
    bool is_bgrx = false;
    if (!capture_shm_frame(st, overlay_cursor, &cap_epoch, &t0, &t1, &tj_pf, &is_bgrx)) return;

    const uint8_t *src = NULL;
    uint32_t sw = 0, sh = 0, stride = 0;
    bool y_inv = false;
    if (!prepare_upright_frame(st, &src, &sw, &sh, &stride, &y_inv)) return;

    uint32_t lw = st->logical_w > 0 ? st->logical_w : (st->out_w > 0 ? st->out_w : sw);
    uint32_t lh = st->logical_h > 0 ? st->logical_h : (st->out_h > 0 ? st->out_h : sh);

    uint32_t dw = (uint32_t)(sw * scale + 0.5);
    uint32_t dh = (uint32_t)(sh * scale + 0.5);
    if (dw < 16) dw = 16;
    if (dh < 16) dh = 16;

    size_t need = (size_t)dw * (size_t)dh * 4;
    if (!ensure_work_buf(st, need)) {
        reply_error("oom");
        return;
    }

    uint32_t *dst32 = (uint32_t *)st->work_buf;
    if (dw == sw && dh == sh) {
        /* 1:1 native-resolution fast copy (SIMD memcpy instead of fixed-point pixel loop). */
        size_t row_bytes = (size_t)sw * 4;
        if (!y_inv && stride == row_bytes) {
            memcpy(st->work_buf, src, need);
        } else {
            for (uint32_t y = 0; y < dh; y++) {
                uint32_t sy = y_inv ? (sh - 1 - y) : y;
                memcpy(st->work_buf + (size_t)y * row_bytes, src + (size_t)sy * stride, row_bytes);
            }
        }
    } else if ((uint64_t)sw * 2 == (uint64_t)dw * 3 && (uint64_t)sh * 2 == (uint64_t)dh * 3 &&
        (dw & 1) == 0 && (dh & 1) == 0) {
        /* Fast 3:2 overlapping-2x2 SWAR approximation (1920x1080 -> 1280x720 at ~0.7ms). */
        downscale_3to2(src, sh, stride, dst32, dw, dh, y_inv);
    } else if ((uint64_t)sw == (uint64_t)dw * 2 && (uint64_t)sh == (uint64_t)dh * 2) {
        downscale_2to1(src, sh, stride, dst32, dw, dh, y_inv);
    } else {
        uint64_t x_step = ((uint64_t)sw << 16) / dw;
        uint64_t y_step = ((uint64_t)sh << 16) / dh;
        for (uint32_t y = 0; y < dh; y++) {
            uint32_t sy = (uint32_t)((y * y_step) >> 16);
            if (sy >= sh) sy = sh - 1;
            if (y_inv) sy = sh - 1 - sy;
            const uint32_t *srow = (const uint32_t *)(src + (size_t)sy * stride);
            uint32_t *drow = dst32 + (size_t)y * dw;
            uint64_t sx_fp = 0;
            for (uint32_t x = 0; x < dw; x++) {
                drow[x] = srow[sx_fp >> 16];
                sx_fp += x_step;
            }
        }
    }

    uint64_t fhash = fast_frame_hash(st->work_buf, need);
    uint64_t cache_hash = fhash;

    if (cur_x >= 0 && cur_y >= 0 && lw > 0 && lh > 0) {
        int scx = (int)((double)cur_x * dw / (double)lw + 0.5);
        int scy = (int)((double)cur_y * dh / (double)lh + 0.5);
        composite_cursor(st->work_buf, dw, dh, scx, scy, is_bgrx);
        cache_hash ^= ((uint64_t)(uint32_t)scx << 32) | (uint64_t)(uint32_t)scy;
    }

    if (!compress_with_cache(st, dw, dh, 0, 0, false, tj_pf, quality, need, cache_hash)) return;
    uint64_t t2 = now_us();
    char out_esc[256];
    json_escape_str(st->out_name, out_esc, sizeof(out_esc));
    printf("{\"ok\":true,\"w\":%u,\"h\":%u,\"src_w\":%u,\"src_h\":%u,\"out_w\":%u,\"out_h\":%u,"
           "\"logical_w\":%u,\"logical_h\":%u,\"logical_x\":%d,\"logical_y\":%d,"
           "\"buf_w\":%u,\"buf_h\":%u,\"scale\":%d,\"transform\":%d,\"output\":\"%s\",\"geom_seq\":%" PRIu64 ","
           "\"ts_ms\":%" PRIu64 ",\"cap_ms\":%.2f,\"enc_ms\":%.2f,\"hash\":\"%016" PRIx64 "\",\"bytes\":%lu}\n",
           dw, dh, sw, sh, st->out_w, st->out_h,
           lw, lh, st->logical_x, st->logical_y,
           st->buf_w, st->buf_h, st->out_scale, st->out_transform, out_esc, st->geom_seq,
           cap_epoch, (t1 - t0) / 1000.0, (t2 - t1) / 1000.0, fhash, st->cache.jpeg_size);
    fwrite(st->cache.jpeg, 1, st->cache.jpeg_size, stdout);
    fflush(stdout);
}

/* ---------- Native 1:1 Region Crop + TurboJPEG ---------- */
static void handle_capture_region(AppState *st, int rx, int ry, int rw, int rh,
                                  int quality, int cur_x, int cur_y, int overlay_cursor) {
    if (quality < 10 || quality > 100) quality = 85;

    uint64_t t0 = 0, t1 = 0, cap_epoch = 0;
    int tj_pf = 0;
    bool is_bgrx = false;
    if (!capture_shm_frame(st, overlay_cursor, &cap_epoch, &t0, &t1, &tj_pf, &is_bgrx)) return;

    const uint8_t *src = NULL;
    uint32_t sw = 0, sh = 0, stride = 0;
    bool y_inv = false;
    if (!prepare_upright_frame(st, &src, &sw, &sh, &stride, &y_inv)) return;

    uint32_t lw = st->logical_w > 0 ? st->logical_w : (st->out_w > 0 ? st->out_w : sw);
    uint32_t lh = st->logical_h > 0 ? st->logical_h : (st->out_h > 0 ? st->out_h : sh);

    /* Map logical output region coordinates into upright buffer pixels on HiDPI/fractional outputs. */
    int bx = rx, by = ry, bw = rw, bh = rh;
    if (lw > 0 && lh > 0 && (lw != sw || lh != sh)) {
        bx = (int)llround((double)rx * (double)sw / (double)lw);
        by = (int)llround((double)ry * (double)sh / (double)lh);
        bw = (int)llround((double)rw * (double)sw / (double)lw);
        bh = (int)llround((double)rh * (double)sh / (double)lh);
    }

    if (bx < 0) bx = 0;
    if (by < 0) by = 0;
    if ((uint32_t)bx >= sw) bx = (int)sw - 1;
    if ((uint32_t)by >= sh) by = (int)sh - 1;
    if (bw < 16) bw = 16;
    if (bh < 16) bh = 16;
    /* Overflow-safe clamp against frame boundaries. */
    if (bw > (int)sw - bx) bw = (int)sw - bx;
    if (bh > (int)sh - by) bh = (int)sh - by;

    uint32_t dw = (uint32_t)bw;
    uint32_t dh = (uint32_t)bh;
    size_t need = (size_t)dw * (size_t)dh * 4;
    if (!ensure_work_buf(st, need)) {
        reply_error("oom");
        return;
    }

    for (uint32_t y = 0; y < dh; y++) {
        uint32_t sy = (uint32_t)by + y;
        if (y_inv) sy = sh - 1 - sy;
        memcpy(st->work_buf + (size_t)y * dw * 4, src + (size_t)sy * stride + (size_t)bx * 4, (size_t)dw * 4);
    }

    uint64_t fhash = fast_frame_hash(st->work_buf, need);
    uint64_t cache_hash = fhash;
    if (cur_x >= 0 && cur_y >= 0 && lw > 0 && lh > 0) {
        /* Map logical output coordinates to upright buffer pixels for HiDPI/rotated outputs. */
        int bcx = (int)((double)cur_x * sw / (double)lw + 0.5);
        int bcy = (int)((double)cur_y * sh / (double)lh + 0.5);
        if (bcx >= bx && bcx < bx + (int)dw && bcy >= by && bcy < by + (int)dh) {
            composite_cursor(st->work_buf, dw, dh, bcx - bx, bcy - by, is_bgrx);
            cache_hash ^= ((uint64_t)(uint32_t)(bcx - bx) << 32) | (uint64_t)(uint32_t)(bcy - by);
        }
    }

    if (!compress_with_cache(st, dw, dh, bx, by, true, tj_pf, quality, need, cache_hash)) return;
    uint64_t t2 = now_us();
    char out_esc[256];
    json_escape_str(st->out_name, out_esc, sizeof(out_esc));
    printf("{\"ok\":true,\"w\":%u,\"h\":%u,\"rx\":%d,\"ry\":%d,\"src_w\":%u,\"src_h\":%u,\"out_w\":%u,\"out_h\":%u,"
           "\"logical_w\":%u,\"logical_h\":%u,\"logical_x\":%d,\"logical_y\":%d,"
           "\"buf_w\":%u,\"buf_h\":%u,\"scale\":%d,\"transform\":%d,\"output\":\"%s\",\"geom_seq\":%" PRIu64 ","
           "\"ts_ms\":%" PRIu64 ",\"cap_ms\":%.2f,\"enc_ms\":%.2f,\"hash\":\"%016" PRIx64 "\",\"bytes\":%lu}\n",
           dw, dh, rx, ry, sw, sh, st->out_w, st->out_h,
           lw, lh, st->logical_x, st->logical_y,
           st->buf_w, st->buf_h, st->out_scale, st->out_transform, out_esc, st->geom_seq,
           cap_epoch, (t1 - t0) / 1000.0, (t2 - t1) / 1000.0, fhash, st->cache.jpeg_size);
    fwrite(st->cache.jpeg, 1, st->cache.jpeg_size, stdout);
    fflush(stdout);
}

/* Alignment-safe 64-bit word scan for dirty x-bounds on a single RGBA row.
 * Uses memcpy so odd-width strides (4-byte aligned, not 8-byte aligned) are UBSan-clean. */
static void scan_diff_row_bounds(const uint8_t *cur_row, const uint8_t *prev_row, uint32_t sw,
                                 uint32_t *min_x_io, uint32_t *max_x_io) {
    uint32_t min_x = *min_x_io;
    uint32_t max_x = *max_x_io;
    uint32_t n_u64 = sw / 2;
    bool odd_tail = (sw & 1U) != 0;

    /* 64-bit word scan from left up to current min_x */
    uint32_t left_lim = (min_x + 1) / 2;
    if (left_lim > n_u64) left_lim = n_u64;
    for (uint32_t i = 0; i < left_lim; i++) {
        uint64_t cw, pw;
        memcpy(&cw, cur_row + (size_t)i * 8, 8);
        memcpy(&pw, prev_row + (size_t)i * 8, 8);
        if (cw != pw) {
            uint32_t px = i * 2;
            uint32_t cpx, ppx;
            memcpy(&cpx, cur_row + (size_t)px * 4, 4);
            memcpy(&ppx, prev_row + (size_t)px * 4, 4);
            if (cpx == ppx && px + 1 < sw) px++;
            if (px < min_x) min_x = px;
            break;
        }
    }
    if (odd_tail && min_x == sw) {
        uint32_t cpx, ppx;
        memcpy(&cpx, cur_row + (size_t)(sw - 1) * 4, 4);
        memcpy(&ppx, prev_row + (size_t)(sw - 1) * 4, 4);
        if (cpx != ppx) min_x = sw - 1;
    }

    /* 64-bit word scan from right down to current max_x */
    if (odd_tail && max_x < sw - 1) {
        uint32_t cpx, ppx;
        memcpy(&cpx, cur_row + (size_t)(sw - 1) * 4, 4);
        memcpy(&ppx, prev_row + (size_t)(sw - 1) * 4, 4);
        if (cpx != ppx) max_x = sw - 1;
    }
    if (max_x < sw - 1) {
        uint32_t right_stop = max_x / 2;
        for (uint32_t i = n_u64; i > right_stop; i--) {
            uint32_t idx = i - 1;
            uint64_t cw, pw;
            memcpy(&cw, cur_row + (size_t)idx * 8, 8);
            memcpy(&pw, prev_row + (size_t)idx * 8, 8);
            if (cw != pw) {
                uint32_t px = idx * 2 + 1;
                if (px >= sw) {
                    px = idx * 2;
                } else {
                    uint32_t cpx, ppx;
                    memcpy(&cpx, cur_row + (size_t)px * 4, 4);
                    memcpy(&ppx, prev_row + (size_t)px * 4, 4);
                    if (cpx == ppx) px = idx * 2;
                }
                if (px > max_x) max_x = px;
                break;
            }
        }
    }

    *min_x_io = min_x;
    *max_x_io = max_x;
}

/* ---------- Native Dirty-Rect Diff Capture (CAP_DIFF) ---------- */
static void handle_capture_diff(AppState *st, int quality, int cur_x, int cur_y,
                                int overlay_cursor, const char *prev_hash_str) {
    if (quality < 10 || quality > 100) quality = 80;

    uint64_t t0 = 0, t1 = 0, cap_epoch = 0;
    int tj_pf = 0;
    bool is_bgrx = false;
    if (!capture_shm_frame(st, overlay_cursor, &cap_epoch, &t0, &t1, &tj_pf, &is_bgrx)) return;

    const uint8_t *src = NULL;
    uint32_t sw = 0, sh = 0, stride = 0;
    bool y_inv = false;
    if (!prepare_upright_frame(st, &src, &sw, &sh, &stride, &y_inv)) return;

    if (sw == 0 || sh == 0 || (size_t)sh > SIZE_MAX / ((size_t)sw * 4)) {
        reply_error("oom");
        return;
    }
    size_t row_bytes = (size_t)sw * 4;
    size_t frame_bytes = row_bytes * (size_t)sh;
    if (!ensure_prev_diff_buf(st, frame_bytes)) {
        reply_error("oom");
        return;
    }

    uint32_t lw = st->logical_w > 0 ? st->logical_w : (st->out_w > 0 ? st->out_w : sw);
    uint32_t lh = st->logical_h > 0 ? st->logical_h : (st->out_h > 0 ? st->out_h : sh);

    bool hash_matches = true;
    if (prev_hash_str && prev_hash_str[0] != '\0') {
        char *end = NULL;
        errno = 0;
        unsigned long long want = strtoull(prev_hash_str, &end, 16);
        if (errno != 0 || end == prev_hash_str || *end != '\0' || !st->prev_diff_valid ||
            (uint64_t)want != st->prev_diff_hash) {
            hash_matches = false;
        }
    }

    bool can_diff = st->prev_diff_valid && st->prev_diff_w == sw && st->prev_diff_h == sh &&
                    st->prev_diff_geom_seq == st->geom_seq && hash_matches;

    bool changed = true;
    bool full_frame = false;
    uint32_t bx = 0, by = 0, bw = sw, bh = sh;
    uint64_t cur_hash = 0;

    if (!can_diff) {
        full_frame = true;
    } else {
        uint32_t min_x = sw, min_y = sh, max_x = 0, max_y = 0;
        bool any_diff = false;

        for (uint32_t y = 0; y < sh; y++) {
            uint32_t sy = y_inv ? (sh - 1 - y) : y;
            const uint8_t *cur_row = src + (size_t)sy * stride;
            const uint8_t *prev_row = st->prev_diff_pixels + (size_t)y * row_bytes;
            if (memcmp(cur_row, prev_row, row_bytes) == 0) continue;

            if (!any_diff) {
                min_y = y;
                any_diff = true;
            }
            max_y = y;

            scan_diff_row_bounds(cur_row, prev_row, sw, &min_x, &max_x);
        }

        if (!any_diff) {
            changed = false;
            cur_hash = st->prev_diff_hash;
            uint64_t t2 = now_us();
            char out_esc[256];
            json_escape_str(st->out_name, out_esc, sizeof(out_esc));
            printf("{\"ok\":true,\"changed\":false,\"full_frame\":false,\"w\":0,\"h\":0,"
                   "\"bbox\":[0,0,0,0],\"logical_bbox\":[0,0,0,0],"
                   "\"src_w\":%u,\"src_h\":%u,\"out_w\":%u,\"out_h\":%u,"
                   "\"logical_w\":%u,\"logical_h\":%u,\"logical_x\":%d,\"logical_y\":%d,"
                   "\"buf_w\":%u,\"buf_h\":%u,\"scale\":%d,\"transform\":%d,\"output\":\"%s\",\"geom_seq\":%" PRIu64 ","
                   "\"ts_ms\":%" PRIu64 ",\"cap_ms\":%.2f,\"enc_ms\":%.2f,\"hash\":\"%016" PRIx64 "\",\"bytes\":0}\n",
                   sw, sh, st->out_w, st->out_h,
                   lw, lh, st->logical_x, st->logical_y,
                   st->buf_w, st->buf_h, st->out_scale, st->out_transform, out_esc, st->geom_seq,
                   cap_epoch, (t1 - t0) / 1000.0, (t2 - t1) / 1000.0, cur_hash);
            fflush(stdout);
            return;
        }

        /* Pad dirty bounding box by 8px on each side and clamp to frame bounds. */
        uint32_t x0 = (min_x > 8) ? (min_x - 8) : 0;
        uint32_t y0 = (min_y > 8) ? (min_y - 8) : 0;
        uint32_t x1 = (max_x + 9 < sw) ? (max_x + 9) : sw;
        uint32_t y1 = (max_y + 9 < sh) ? (max_y + 9) : sh;
        bw = x1 - x0;
        bh = y1 - y0;
        if (bw < 16 && sw >= 16) {
            uint32_t need_x = 16 - bw;
            uint32_t shift_l = need_x / 2;
            x0 = (x0 > shift_l) ? (x0 - shift_l) : 0;
            bw = (x0 + 16 <= sw) ? 16 : (sw - x0);
        }
        if (bh < 16 && sh >= 16) {
            uint32_t need_y = 16 - bh;
            uint32_t shift_u = need_y / 2;
            y0 = (y0 > shift_u) ? (y0 - shift_u) : 0;
            bh = (y0 + 16 <= sh) ? 16 : (sh - y0);
        }
        bx = x0;
        by = y0;

        /* If >65% of screen area changed, promote to full frame. */
        double area_ratio = ((double)bw * (double)bh) / ((double)sw * (double)sh);
        if (area_ratio > 0.65) {
            bx = 0;
            by = 0;
            bw = sw;
            bh = sh;
            full_frame = true;
        }
    }

    size_t need = (size_t)bw * (size_t)bh * 4;
    if (!ensure_work_buf(st, need)) {
        reply_error("oom");
        return;
    }

    for (uint32_t y = 0; y < bh; y++) {
        uint32_t sy = y_inv ? (sh - 1 - (by + y)) : (by + y);
        memcpy(st->work_buf + (size_t)y * bw * 4,
               src + (size_t)sy * stride + (size_t)bx * 4,
               (size_t)bw * 4);
    }

    uint64_t crop_hash = fast_frame_hash(st->work_buf, need);
    uint64_t diff_cache_hash = crop_hash;
    if (cur_x >= 0 && cur_y >= 0 && lw > 0 && lh > 0) {
        int bcx = (int)((double)cur_x * sw / (double)lw + 0.5);
        int bcy = (int)((double)cur_y * sh / (double)lh + 0.5);
        if (bcx >= (int)bx && bcx < (int)(bx + bw) && bcy >= (int)by && bcy < (int)(by + bh)) {
            composite_cursor(st->work_buf, bw, bh, bcx - (int)bx, bcy - (int)by, is_bgrx);
            diff_cache_hash ^= ((uint64_t)(uint32_t)(bcx - (int)bx) << 32) | (uint64_t)(uint32_t)(bcy - (int)by);
        }
    }

    if (!compress_with_cache(st, bw, bh, (int)bx, (int)by, !full_frame, tj_pf, quality, need, diff_cache_hash)) return;

    /* Publish the new baseline only after encoding succeeds so errors never desync CAP_DIFF. */
    if (full_frame) {
        for (uint32_t y = 0; y < sh; y++) {
            uint32_t sy = y_inv ? (sh - 1 - y) : y;
            memcpy(st->prev_diff_pixels + (size_t)y * row_bytes, src + (size_t)sy * stride, row_bytes);
        }
    } else {
        for (uint32_t y = 0; y < bh; y++) {
            uint32_t sy = y_inv ? (sh - 1 - (by + y)) : (by + y);
            memcpy(st->prev_diff_pixels + (size_t)(by + y) * row_bytes + (size_t)bx * 4,
                   src + (size_t)sy * stride + (size_t)bx * 4,
                   (size_t)bw * 4);
        }
    }
    cur_hash = fast_frame_hash(st->prev_diff_pixels, frame_bytes);
    st->prev_diff_w = sw;
    st->prev_diff_h = sh;
    st->prev_diff_geom_seq = st->geom_seq;
    st->prev_diff_hash = cur_hash;
    st->prev_diff_valid = true;

    int lbx = (lw == sw) ? (int)bx : (int)llround((double)bx * (double)lw / (double)sw);
    int lby = (lh == sh) ? (int)by : (int)llround((double)by * (double)lh / (double)sh);
    int lbw = (lw == sw) ? (int)bw : (int)llround((double)bw * (double)lw / (double)sw);
    int lbh = (lh == sh) ? (int)bh : (int)llround((double)bh * (double)lh / (double)sh);

    uint64_t t2 = now_us();
    char out_esc[256];
    json_escape_str(st->out_name, out_esc, sizeof(out_esc));
    printf("{\"ok\":true,\"changed\":%s,\"full_frame\":%s,\"w\":%u,\"h\":%u,"
           "\"bbox\":[%u,%u,%u,%u],\"logical_bbox\":[%d,%d,%d,%d],"
           "\"src_w\":%u,\"src_h\":%u,\"out_w\":%u,\"out_h\":%u,"
           "\"logical_w\":%u,\"logical_h\":%u,\"logical_x\":%d,\"logical_y\":%d,"
           "\"buf_w\":%u,\"buf_h\":%u,\"scale\":%d,\"transform\":%d,\"output\":\"%s\",\"geom_seq\":%" PRIu64 ","
           "\"ts_ms\":%" PRIu64 ",\"cap_ms\":%.2f,\"enc_ms\":%.2f,\"hash\":\"%016" PRIx64 "\",\"bytes\":%lu}\n",
           changed ? "true" : "false", full_frame ? "true" : "false", bw, bh,
           bx, by, bw, bh, lbx, lby, lbw, lbh,
           sw, sh, st->out_w, st->out_h,
           lw, lh, st->logical_x, st->logical_y,
           st->buf_w, st->buf_h, st->out_scale, st->out_transform, out_esc, st->geom_seq,
           cap_epoch, (t1 - t0) / 1000.0, (t2 - t1) / 1000.0, cur_hash, st->cache.jpeg_size);
    fwrite(st->cache.jpeg, 1, st->cache.jpeg_size, stdout);
    fflush(stdout);
}

static bool parse_button_code(const char *name, uint32_t *code_out) {
    if (strcmp(name, "left") == 0) { *code_out = BTN_LEFT; return true; }
    if (strcmp(name, "right") == 0) { *code_out = BTN_RIGHT; return true; }
    if (strcmp(name, "middle") == 0) { *code_out = BTN_MIDDLE; return true; }
    char *end = NULL;
    errno = 0;
    unsigned long v = strtoul(name, &end, 10);
    if (errno != 0 || end == name || *end != '\0' || v == 0 || v > UINT32_MAX) return false;
    *code_out = (uint32_t)v;
    return true;
}

static void logical_to_panel_pointer(int32_t tr, uint32_t x, uint32_t y,
                                     uint32_t lw, uint32_t lh,
                                     uint32_t *px_out, uint32_t *py_out,
                                     uint32_t *ex_out, uint32_t *ey_out) {
    switch (tr) {
        case WL_OUTPUT_TRANSFORM_90:
            *px_out = y;
            *py_out = lw - 1 - x;
            *ex_out = lh;
            *ey_out = lw;
            break;
        case WL_OUTPUT_TRANSFORM_180:
            *px_out = lw - 1 - x;
            *py_out = lh - 1 - y;
            *ex_out = lw;
            *ey_out = lh;
            break;
        case WL_OUTPUT_TRANSFORM_270:
            *px_out = lh - 1 - y;
            *py_out = x;
            *ex_out = lh;
            *ey_out = lw;
            break;
        case WL_OUTPUT_TRANSFORM_FLIPPED:
            *px_out = lw - 1 - x;
            *py_out = y;
            *ex_out = lw;
            *ey_out = lh;
            break;
        case WL_OUTPUT_TRANSFORM_FLIPPED_90:
            *px_out = y;
            *py_out = x;
            *ex_out = lh;
            *ey_out = lw;
            break;
        case WL_OUTPUT_TRANSFORM_FLIPPED_180:
            *px_out = x;
            *py_out = lh - 1 - y;
            *ex_out = lw;
            *ey_out = lh;
            break;
        case WL_OUTPUT_TRANSFORM_FLIPPED_270:
            *px_out = lh - 1 - y;
            *py_out = lw - 1 - x;
            *ex_out = lh;
            *ey_out = lw;
            break;
        default:
            *px_out = x;
            *py_out = y;
            *ex_out = lw;
            *ey_out = lh;
            break;
    }
}

static void cleanup_state(AppState *st) {
    /* Watchdog: unconditionally release all held buttons, keys, and modifiers before teardown.
     * Sync before destroying vptr/vkbd so the compositor forwards releases prior to disconnect. */
    (void)release_all_inputs(st, NULL, NULL, true);

    if (st->tj) tjDestroy(st->tj);
    free(st->work_buf);
    free(st->rot_buf);
    free(st->prev_diff_pixels);
    free(st->cache.pixels);
    if (st->cache.jpeg) tjFree(st->cache.jpeg);
    free_raw_shm(st);
    free_shm_buffer(st);
    if (st->vkbd) zwp_virtual_keyboard_v1_destroy(st->vkbd);
    if (st->vkbd_mgr) zwp_virtual_keyboard_manager_v1_destroy(st->vkbd_mgr);
    if (st->vptr) zwlr_virtual_pointer_v1_destroy(st->vptr);
    if (st->vptr_mgr) zwlr_virtual_pointer_manager_v1_destroy(st->vptr_mgr);
    if (st->screencopy_mgr) zwlr_screencopy_manager_v1_destroy(st->screencopy_mgr);
    for (int i = 0; i < MAX_OUTPUTS; i++) {
        if (st->outputs[i].in_use) {
            if (st->outputs[i].xdg) {
                zxdg_output_v1_destroy(st->outputs[i].xdg);
                st->outputs[i].xdg = NULL;
            }
            if (st->outputs[i].wl) {
                wl_output_destroy(st->outputs[i].wl);
                st->outputs[i].wl = NULL;
            }
            st->outputs[i].in_use = false;
        }
    }
    if (st->xdg_out_mgr) zxdg_output_manager_v1_destroy(st->xdg_out_mgr);
    st->output = NULL;
    st->active_output = -1;
    if (st->seat) wl_seat_destroy(st->seat);
    if (st->shm) wl_shm_destroy(st->shm);
    if (st->registry) wl_registry_destroy(st->registry);
    if (st->display) wl_display_disconnect(st->display);
}

int main(void) {
    struct sigaction sa;
    memset(&sa, 0, sizeof(sa));
    sa.sa_handler = on_term_signal;
    sigaction(SIGINT, &sa, NULL);
    sigaction(SIGTERM, &sa, NULL);
    signal(SIGPIPE, SIG_IGN);

    atexit(cleanup_raw_shm_atexit);

    AppState st;
    memset(&st, 0, sizeof(st));
    st.shm_fd = -1;
    st.raw_shm_fd = -1;
    st.active_output = -1;
    st.out_scale = 1;
    st.geom_seq = 1;

    st.display = wl_display_connect(NULL);
    if (!st.display) {
        fprintf(stderr, "seatbox_wl: failed to connect to Wayland display\n");
        return 1;
    }
    st.registry = wl_display_get_registry(st.display);
    wl_registry_add_listener(st.registry, &reg_listener, &st);
    if (!sync_display(st.display) ||
        !sync_display(st.display) || /* receive wl_output modes & bind xdg_output */
        !sync_display(st.display)) { /* receive xdg_output logical_size/position */
        fprintf(stderr, "seatbox_wl: wayland bootstrap sync timed out\n");
        cleanup_state(&st);
        return 1;
    }

    rebind_virtual_pointer(&st);
    setup_virtual_keyboard(&st);
    if (!sync_display(st.display)) {
        fprintf(stderr, "seatbox_wl: wayland input sync timed out\n");
        cleanup_state(&st);
        return 1;
    }

    st.tj = tjInitCompress();
    if (!st.tj) {
        fprintf(stderr, "seatbox_wl: tjInitCompress failed\n");
        cleanup_state(&st);
        return 1;
    }

    char line[512];
    while (!g_stop_requested && fgets(line, sizeof(line), stdin)) {
        size_t n = strlen(line);
        while (n > 0 && (line[n - 1] == '\n' || line[n - 1] == '\r')) line[--n] = '\0';
        if (n == 0) continue;

        if (strcmp(line, "PING") == 0) {
            poll_wayland_events(&st);
            uint32_t lw = st.logical_w > 0 ? st.logical_w : st.out_w;
            uint32_t lh = st.logical_h > 0 ? st.logical_h : st.out_h;
            char out_esc[256];
            json_escape_str(st.out_name, out_esc, sizeof(out_esc));
            printf("{\"ok\":true,\"w\":%u,\"h\":%u,\"out_w\":%u,\"out_h\":%u,"
                   "\"logical_w\":%u,\"logical_h\":%u,\"logical_x\":%d,\"logical_y\":%d,"
                   "\"scale\":%d,\"transform\":%d,\"output\":\"%s\",\"outputs\":%d,"
                   "\"geom_seq\":%" PRIu64 ",\"has_screencopy\":%s,\"has_pointer\":%s,\"has_keyboard\":%s}\n",
                   lw, lh, st.out_w, st.out_h,
                   lw, lh, st.logical_x, st.logical_y,
                   st.out_scale, st.out_transform, out_esc, count_outputs(&st), st.geom_seq,
                   st.screencopy_mgr ? "true" : "false",
                   st.vptr ? "true" : "false",
                   st.vkbd ? "true" : "false");
            fflush(stdout);
        } else if (strncmp(line, "OUTPUT ", 7) == 0) {
            poll_wayland_events(&st);
            const char *want = line + 7;
            int found = -1;
            for (int attempt = 0; attempt < 3 && found < 0; attempt++) {
                if (attempt > 0 && !sync_display(st.display)) break;
                for (int i = 0; i < MAX_OUTPUTS; i++) {
                    if (st.outputs[i].in_use && strcmp(st.outputs[i].name, want) == 0) {
                        found = i;
                        break;
                    }
                }
            }
            if (found < 0) {
                reply_error("output_not_found");
            } else {
                if (!st.outputs[found].has_logical_size || st.outputs[found].w == 0) {
                    (void)sync_display(st.display);
                }
                st.active_output = found;
                sync_active_output(&st);
                rebind_virtual_pointer(&st);
                (void)sync_display(st.display);
                uint32_t lw = st.logical_w > 0 ? st.logical_w : st.out_w;
                uint32_t lh = st.logical_h > 0 ? st.logical_h : st.out_h;
                char out_esc[256];
                json_escape_str(st.out_name, out_esc, sizeof(out_esc));
                printf("{\"ok\":true,\"w\":%u,\"h\":%u,\"out_w\":%u,\"out_h\":%u,"
                       "\"logical_w\":%u,\"logical_h\":%u,\"logical_x\":%d,\"logical_y\":%d,"
                       "\"scale\":%d,\"transform\":%d,\"output\":\"%s\",\"outputs\":%d,\"geom_seq\":%" PRIu64 "}\n",
                       lw, lh, st.out_w, st.out_h,
                       lw, lh, st.logical_x, st.logical_y,
                       st.out_scale, st.out_transform, out_esc, count_outputs(&st), st.geom_seq);
                fflush(stdout);
            }
        } else if (strcmp(line, "CAP_RAW") == 0 || strncmp(line, "CAP_RAW ", 8) == 0) {
            poll_wayland_events(&st);
            double scale = 1.0;
            int ov = 0;
            if (line[7] == ' ') {
                int parsed = sscanf(line + 8, "%lf %d", &scale, &ov);
                if (parsed < 1) {
                    reply_error("bad_cap_raw_args");
                    continue;
                }
            }
            handle_capture_raw(&st, scale, ov);
        } else if (strcmp(line, "CAP_DIFF") == 0 || strncmp(line, "CAP_DIFF ", 9) == 0) {
            poll_wayland_events(&st);
            int quality = 80, cx = -1, cy = -1, ov = 0;
            char prev_h[64] = {0};
            if (line[8] == ' ') {
                sscanf(line + 9, "%d %d %d %d %63s", &quality, &cx, &cy, &ov, prev_h);
            }
            handle_capture_diff(&st, quality, cx, cy, ov, prev_h);
        } else if (strncmp(line, "CAP_REGION ", 11) == 0) {
            poll_wayland_events(&st);
            int rx = 0, ry = 0, rw = 640, rh = 360, quality = 85, cx = -1, cy = -1, ov = 0;
            if (sscanf(line + 11, "%d %d %d %d %d %d %d %d", &rx, &ry, &rw, &rh, &quality, &cx, &cy, &ov) < 4) {
                reply_error("bad_cap_region_args");
                continue;
            }
            handle_capture_region(&st, rx, ry, rw, rh, quality, cx, cy, ov);
        } else if (strcmp(line, "CAP") == 0 || strncmp(line, "CAP ", 4) == 0) {
            poll_wayland_events(&st);
            double scale = 0.6667;
            int quality = 75, cx = -1, cy = -1, ov = 1;
            if (line[3] == ' ') {
                int parsed = sscanf(line + 4, "%lf %d %d %d %d", &scale, &quality, &cx, &cy, &ov);
                if (parsed < 1) {
                    reply_error("bad_cap_args");
                    continue;
                }
            }
            handle_capture(&st, scale, quality, cx, cy, ov);
        } else if (strncmp(line, "MOVE ", 5) == 0) {
            poll_wayland_events(&st);
            int x = 0, y = 0;
            uint32_t mw = st.logical_w > 0 ? st.logical_w : st.out_w;
            uint32_t mh = st.logical_h > 0 ? st.logical_h : st.out_h;
            if (st.vptr && sscanf(line + 5, "%d %d", &x, &y) == 2 && mw > 0 && mh > 0) {
                if (x < 0) x = 0;
                if (y < 0) y = 0;
                if ((uint32_t)x >= mw) x = (int)mw - 1;
                if ((uint32_t)y >= mh) y = (int)mh - 1;
                uint32_t px = (uint32_t)x, py = (uint32_t)y, ex = mw, ey = mh;
                if (st.vptr_ver >= 2 && st.output) {
                    logical_to_panel_pointer(st.out_transform, (uint32_t)x, (uint32_t)y,
                                             mw, mh, &px, &py, &ex, &ey);
                }
                zwlr_virtual_pointer_v1_motion_absolute(st.vptr, (uint32_t)now_ms(),
                                                        px, py, ex, ey);
                zwlr_virtual_pointer_v1_frame(st.vptr);
                wl_display_flush(st.display);
                printf("{\"ok\":true}\n");
                fflush(stdout);
            } else {
                reply_error("move_failed");
            }
        } else if (strncmp(line, "REL ", 4) == 0) {
            double dx = 0, dy = 0;
            if (st.vptr && sscanf(line + 4, "%lf %lf", &dx, &dy) == 2 && isfinite(dx) && isfinite(dy)) {
                zwlr_virtual_pointer_v1_motion(st.vptr, (uint32_t)now_ms(),
                                               wl_fixed_from_double(dx), wl_fixed_from_double(dy));
                zwlr_virtual_pointer_v1_frame(st.vptr);
                wl_display_flush(st.display);
                printf("{\"ok\":true}\n");
                fflush(stdout);
            } else {
                reply_error("rel_failed");
            }
        } else if (strncmp(line, "BTN ", 4) == 0) {
            uint32_t code = 0;
            int down = 0;
            char name[32] = {0};
            if (st.vptr && sscanf(line + 4, "%31s %d", name, &down) == 2 &&
                (down == 0 || down == 1) && parse_button_code(name, &code)) {
                if (down && !track_held_code(st.held_btns, &st.n_held_btns, MAX_HELD_BTNS, code, true)) {
                    reply_error("held_btn_limit");
                } else {
                    zwlr_virtual_pointer_v1_button(st.vptr, (uint32_t)now_ms(), code,
                                                   down ? WL_POINTER_BUTTON_STATE_PRESSED
                                                        : WL_POINTER_BUTTON_STATE_RELEASED);
                    zwlr_virtual_pointer_v1_frame(st.vptr);
                    if (!flush_display(st.display)) {
                        if (down) (void)track_held_code(st.held_btns, &st.n_held_btns, MAX_HELD_BTNS, code, false);
                        reply_error("wayland_flush_failed");
                    } else {
                        if (!down) (void)track_held_code(st.held_btns, &st.n_held_btns, MAX_HELD_BTNS, code, false);
                        printf("{\"ok\":true}\n");
                        fflush(stdout);
                    }
                }
            } else {
                reply_error("btn_failed");
            }
        } else if (strncmp(line, "SCROLL ", 7) == 0) {
            double dx = 0, dy = 0;
            if (st.vptr && sscanf(line + 7, "%lf %lf", &dx, &dy) == 2 && isfinite(dx) && isfinite(dy)) {
                uint32_t t = (uint32_t)now_ms();
                zwlr_virtual_pointer_v1_axis_source(st.vptr, WL_POINTER_AXIS_SOURCE_WHEEL);
                if (dy != 0.0) {
                    zwlr_virtual_pointer_v1_axis_discrete(st.vptr, t, WL_POINTER_AXIS_VERTICAL_SCROLL,
                                                          wl_fixed_from_double(dy * 15.0),
                                                          (int32_t)(dy > 0 ? ceil(dy) : floor(dy)));
                }
                if (dx != 0.0) {
                    zwlr_virtual_pointer_v1_axis_discrete(st.vptr, t, WL_POINTER_AXIS_HORIZONTAL_SCROLL,
                                                          wl_fixed_from_double(dx * 15.0),
                                                          (int32_t)(dx > 0 ? ceil(dx) : floor(dx)));
                }
                zwlr_virtual_pointer_v1_frame(st.vptr);
                wl_display_flush(st.display);
                printf("{\"ok\":true}\n");
                fflush(stdout);
            } else {
                reply_error("scroll_failed");
            }
        } else if (strncmp(line, "KEY ", 4) == 0) {
            uint32_t code = 0;
            int down = 0;
            if (st.vkbd && sscanf(line + 4, "%u %d", &code, &down) == 2 && (down == 0 || down == 1)) {
                if (down && !track_held_code(st.held_keys, &st.n_held_keys, MAX_HELD_KEYS, code, true)) {
                    reply_error("held_key_limit");
                } else {
                    zwp_virtual_keyboard_v1_key(st.vkbd, (uint32_t)now_ms(), code,
                                                down ? WL_KEYBOARD_KEY_STATE_PRESSED
                                                     : WL_KEYBOARD_KEY_STATE_RELEASED);
                    if (!flush_display(st.display)) {
                        if (down) (void)track_held_code(st.held_keys, &st.n_held_keys, MAX_HELD_KEYS, code, false);
                        reply_error("wayland_flush_failed");
                    } else {
                        if (!down) (void)track_held_code(st.held_keys, &st.n_held_keys, MAX_HELD_KEYS, code, false);
                        printf("{\"ok\":true}\n");
                        fflush(stdout);
                    }
                }
            } else {
                reply_error("key_failed");
            }
        } else if (strncmp(line, "MODS ", 5) == 0) {
            uint32_t dep = 0, lat = 0, loc = 0, grp = 0;
            if (st.vkbd && sscanf(line + 5, "%u %u %u %u", &dep, &lat, &loc, &grp) >= 1) {
                zwp_virtual_keyboard_v1_modifiers(st.vkbd, dep, lat, loc, grp);
                wl_display_flush(st.display);
                st.held_mods_dep = dep;
                st.held_mods_lat = lat;
                st.held_mods_loc = loc;
                st.held_mods_grp = grp;
                printf("{\"ok\":true}\n");
                fflush(stdout);
            } else {
                reply_error("mods_failed");
            }
        } else if (strcmp(line, "RELEASE_ALL") == 0) {
            int nb = 0, nk = 0;
            bool had_mods = (st.held_mods_dep || st.held_mods_lat || st.held_mods_loc || st.held_mods_grp);
            bool ok = release_all_inputs(&st, &nb, &nk, true);
            printf("{\"ok\":%s,\"buttons_released\":%d,\"keys_released\":%d,\"mods_cleared\":%s}\n",
                   ok ? "true" : "false", nb, nk, had_mods ? "true" : "false");
            fflush(stdout);
        } else if (strcmp(line, "QUIT") == 0) {
            printf("{\"ok\":true}\n");
            fflush(stdout);
            break;
        } else {
            reply_error("unknown_cmd");
        }
    }

    cleanup_state(&st);
    return 0;
}
