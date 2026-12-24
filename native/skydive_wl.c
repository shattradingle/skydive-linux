#define _GNU_SOURCE
#include <errno.h>
#include <fcntl.h>
#include <inttypes.h>
#include <limits.h>
#include <linux/input-event-codes.h>
#include <math.h>
#include <poll.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <time.h>
#include <unistd.h>

#include <turbojpeg.h>
#include <wayland-client.h>
#include <xkbcommon/xkbcommon.h>

#include "gen/virtual-keyboard-unstable-v1-client-protocol.h"
#include "gen/wlr-screencopy-unstable-v1-client-protocol.h"
#include "gen/wlr-virtual-pointer-unstable-v1-client-protocol.h"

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
    uint32_t w;
    uint32_t h;
    int rx;
    int ry;
    int format;
    int quality;
    bool is_region;
} JpegCache;

#define MAX_OUTPUTS 16

typedef struct AppState AppState;

typedef struct {
    AppState *app;
    struct wl_output *wl;
    uint32_t reg_id;
    uint32_t w;
    uint32_t h;
    int32_t x;
    int32_t y;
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
    OutputEntry outputs[MAX_OUTPUTS];
    int active_output;
    struct zwlr_screencopy_manager_v1 *screencopy_mgr;
    uint32_t screencopy_ver;
    struct zwlr_virtual_pointer_manager_v1 *vptr_mgr;
    struct zwlr_virtual_pointer_v1 *vptr;
    struct zwp_virtual_keyboard_manager_v1 *vkbd_mgr;
    struct zwp_virtual_keyboard_v1 *vkbd;

    uint32_t out_w;
    uint32_t out_h;
    int32_t out_x;
    int32_t out_y;
    int32_t out_scale;
    int32_t out_transform;
    char out_name[64];
    uint64_t geom_seq;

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

    /* Per-capture state */
    bool cap_pending_copy;
    bool cap_done;
    bool cap_failed;
    uint32_t cap_flags;
    uint32_t cap_w;
    uint32_t cap_h;
    uint32_t cap_stride;
    uint32_t cap_format;

    /* Reused work buffer + JPEG reuse cache + TurboJPEG handle */
    uint8_t *work_buf;
    size_t work_buf_cap;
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
}

static void sync_active_output(AppState *st) {
    if (st->active_output >= 0 && st->active_output < MAX_OUTPUTS &&
        st->outputs[st->active_output].in_use) {
        OutputEntry *e = &st->outputs[st->active_output];
        bool changed = (st->output != e->wl || st->out_w != e->w || st->out_h != e->h ||
                        st->out_x != e->x || st->out_y != e->y ||
                        st->out_scale != e->scale || st->out_transform != e->transform ||
                        strncmp(st->out_name, e->name, sizeof(st->out_name) - 1) != 0);
        st->output = e->wl;
        st->out_w = e->w;
        st->out_h = e->h;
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
    st->out_x = 0;
    st->out_y = 0;
    st->out_scale = 1;
    st->out_transform = 0;
    st->out_name[0] = '\0';
    st->geom_seq++;
    invalidate_jpeg_cache(st);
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
            if (st->active_output < 0) {
                st->active_output = slot;
                sync_active_output(st);
            }
        }
    } else if (strcmp(iface, zwlr_screencopy_manager_v1_interface.name) == 0 && !st->screencopy_mgr) {
        uint32_t v = ver < 3 ? ver : 3;
        st->screencopy_ver = v;
        st->screencopy_mgr = wl_registry_bind(reg, id, &zwlr_screencopy_manager_v1_interface, v);
    } else if (strcmp(iface, zwlr_virtual_pointer_manager_v1_interface.name) == 0 && !st->vptr_mgr) {
        uint32_t v = ver < 2 ? ver : 2;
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
            if (st->outputs[i].wl) wl_output_destroy(st->outputs[i].wl);
            memset(&st->outputs[i], 0, sizeof(st->outputs[i]));
            if (was_active) {
                st->active_output = -1;
                for (int j = 0; j < MAX_OUTPUTS; j++) {
                    if (st->outputs[j].in_use) { st->active_output = j; break; }
                }
                sync_active_output(st);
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
    int fd = memfd_create("skydive-shm", MFD_CLOEXEC);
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
        int fd = memfd_create("skydive-keymap", MFD_CLOEXEC);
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

/* ---------- Fast 64-bit FNV-1a stride-sampled hash ---------- */
static uint64_t fast_frame_hash(const uint8_t *buf, size_t nbytes) {
    uint64_t h = 14695981039346656037ULL;
    size_t step = 64; /* sample every 16 pixels (64 bytes) */
    for (size_t i = 0; i + 8 <= nbytes; i += step) {
        uint64_t v;
        memcpy(&v, buf + i, 8);
        h ^= v;
        h *= 1099511628211ULL;
    }
    return h;
}

static void reply_error(const char *msg) {
    printf("{\"ok\":false,\"error\":\"%s\"}\n", msg);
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

    while (!st->cap_done && !st->cap_failed) {
        if (wl_display_dispatch(st->display) < 0) {
            st->cap_failed = true;
            break;
        }
    }
    zwlr_screencopy_frame_v1_destroy(frame);
    *t1_out = now_us();

    if (st->cap_failed || !st->shm_data) {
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
                                bool is_region, int tj_pf, int quality, size_t need) {
    /* Compare exact encoder inputs, including cursor and region geometry. */
    JpegCache *c = &st->cache;
    bool reuse = c->jpeg && c->pixels && c->w == dw && c->h == dh &&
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

/* ---------- Capture + Downscale + Composite + TurboJPEG ---------- */
static void handle_capture(AppState *st, double scale, int quality, int cur_x, int cur_y, int overlay_cursor) {
    if (!isfinite(scale) || scale <= 0.05 || scale > 1.0) scale = 0.6667;
    if (quality < 10 || quality > 100) quality = 75;

    uint64_t t0 = 0, t1 = 0, cap_epoch = 0;
    int tj_pf = 0;
    bool is_bgrx = false;
    if (!capture_shm_frame(st, overlay_cursor, &cap_epoch, &t0, &t1, &tj_pf, &is_bgrx)) return;

    uint32_t sw = st->buf_w;
    uint32_t sh = st->buf_h;
    uint32_t stride = st->buf_stride;
    bool y_inv = (st->cap_flags & ZWLR_SCREENCOPY_FRAME_V1_FLAGS_Y_INVERT) != 0;

    uint32_t dw = (uint32_t)(sw * scale + 0.5);
    uint32_t dh = (uint32_t)(sh * scale + 0.5);
    if (dw < 16) dw = 16;
    if (dh < 16) dh = 16;

    size_t need = (size_t)dw * (size_t)dh * 4;
    if (!ensure_work_buf(st, need)) {
        reply_error("oom");
        return;
    }

    const uint8_t *src = (const uint8_t *)st->shm_data;
    uint32_t *dst32 = (uint32_t *)st->work_buf;
    if ((uint64_t)sw * 2 == (uint64_t)dw * 3 && (uint64_t)sh * 2 == (uint64_t)dh * 3 &&
        (dw & 1) == 0 && (dh & 1) == 0) {
        /* Exact 3:2 SWAR area filter (1920x1080 -> 1280x720) preserves 1px strokes at ~0.7ms. */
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

    if (cur_x >= 0 && cur_y >= 0 && st->out_w > 0 && st->out_h > 0) {
        int scx = (int)((double)cur_x * dw / (double)st->out_w + 0.5);
        int scy = (int)((double)cur_y * dh / (double)st->out_h + 0.5);
        composite_cursor(st->work_buf, dw, dh, scx, scy, is_bgrx);
    }

    if (!compress_with_cache(st, dw, dh, 0, 0, false, tj_pf, quality, need)) return;
    uint64_t t2 = now_us();
    printf("{\"ok\":true,\"w\":%u,\"h\":%u,\"src_w\":%u,\"src_h\":%u,\"out_w\":%u,\"out_h\":%u,"
           "\"scale\":%d,\"transform\":%d,\"output\":\"%s\",\"geom_seq\":%" PRIu64 ","
           "\"ts_ms\":%" PRIu64 ",\"cap_ms\":%.2f,\"enc_ms\":%.2f,\"hash\":\"%016" PRIx64 "\",\"bytes\":%lu}\n",
           dw, dh, sw, sh, st->out_w, st->out_h,
           st->out_scale, st->out_transform, st->out_name, st->geom_seq,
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

    uint32_t sw = st->buf_w;
    uint32_t sh = st->buf_h;
    uint32_t stride = st->buf_stride;
    bool y_inv = (st->cap_flags & ZWLR_SCREENCOPY_FRAME_V1_FLAGS_Y_INVERT) != 0;

    if (rx < 0) rx = 0;
    if (ry < 0) ry = 0;
    if ((uint32_t)rx >= sw) rx = (int)sw - 1;
    if ((uint32_t)ry >= sh) ry = (int)sh - 1;
    if (rw < 16) rw = 16;
    if (rh < 16) rh = 16;
    /* Overflow-safe clamp against frame boundaries. */
    if (rw > (int)sw - rx) rw = (int)sw - rx;
    if (rh > (int)sh - ry) rh = (int)sh - ry;

    uint32_t dw = (uint32_t)rw;
    uint32_t dh = (uint32_t)rh;
    size_t need = (size_t)dw * (size_t)dh * 4;
    if (!ensure_work_buf(st, need)) {
        reply_error("oom");
        return;
    }

    const uint8_t *src = (const uint8_t *)st->shm_data;
    for (uint32_t y = 0; y < dh; y++) {
        uint32_t sy = (uint32_t)ry + y;
        if (y_inv) sy = sh - 1 - sy;
        memcpy(st->work_buf + (size_t)y * dw * 4, src + (size_t)sy * stride + (size_t)rx * 4, (size_t)dw * 4);
    }

    uint64_t fhash = fast_frame_hash(st->work_buf, need);
    if (cur_x >= 0 && cur_y >= 0 && st->out_w > 0 && st->out_h > 0) {
        /* Map logical output coordinates to buffer pixels for HiDPI outputs. */
        int bcx = (int)((double)cur_x * sw / (double)st->out_w + 0.5);
        int bcy = (int)((double)cur_y * sh / (double)st->out_h + 0.5);
        if (bcx >= rx && bcx < rx + (int)dw && bcy >= ry && bcy < ry + (int)dh) {
            composite_cursor(st->work_buf, dw, dh, bcx - rx, bcy - ry, is_bgrx);
        }
    }

    if (!compress_with_cache(st, dw, dh, rx, ry, true, tj_pf, quality, need)) return;
    uint64_t t2 = now_us();
    printf("{\"ok\":true,\"w\":%u,\"h\":%u,\"rx\":%d,\"ry\":%d,\"src_w\":%u,\"src_h\":%u,\"out_w\":%u,\"out_h\":%u,"
           "\"scale\":%d,\"transform\":%d,\"output\":\"%s\",\"geom_seq\":%" PRIu64 ","
           "\"ts_ms\":%" PRIu64 ",\"cap_ms\":%.2f,\"enc_ms\":%.2f,\"hash\":\"%016" PRIx64 "\",\"bytes\":%lu}\n",
           dw, dh, rx, ry, sw, sh, st->out_w, st->out_h,
           st->out_scale, st->out_transform, st->out_name, st->geom_seq,
           cap_epoch, (t1 - t0) / 1000.0, (t2 - t1) / 1000.0, fhash, st->cache.jpeg_size);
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

static void cleanup_state(AppState *st) {
    if (st->tj) tjDestroy(st->tj);
    free(st->work_buf);
    free(st->cache.pixels);
    if (st->cache.jpeg) tjFree(st->cache.jpeg);
    free_shm_buffer(st);
    if (st->vkbd) zwp_virtual_keyboard_v1_destroy(st->vkbd);
    if (st->vkbd_mgr) zwp_virtual_keyboard_manager_v1_destroy(st->vkbd_mgr);
    if (st->vptr) zwlr_virtual_pointer_v1_destroy(st->vptr);
    if (st->vptr_mgr) zwlr_virtual_pointer_manager_v1_destroy(st->vptr_mgr);
    if (st->screencopy_mgr) zwlr_screencopy_manager_v1_destroy(st->screencopy_mgr);
    for (int i = 0; i < MAX_OUTPUTS; i++) {
        if (st->outputs[i].in_use && st->outputs[i].wl) {
            wl_output_destroy(st->outputs[i].wl);
            st->outputs[i].wl = NULL;
            st->outputs[i].in_use = false;
        }
    }
    st->output = NULL;
    st->active_output = -1;
    if (st->seat) wl_seat_destroy(st->seat);
    if (st->shm) wl_shm_destroy(st->shm);
    if (st->registry) wl_registry_destroy(st->registry);
    if (st->display) wl_display_disconnect(st->display);
}

int main(void) {
    AppState st;
    memset(&st, 0, sizeof(st));
    st.shm_fd = -1;
    st.active_output = -1;
    st.out_scale = 1;
    st.geom_seq = 1;

    st.display = wl_display_connect(NULL);
    if (!st.display) {
        fprintf(stderr, "skydive_wl: failed to connect to Wayland display\n");
        return 1;
    }
    st.registry = wl_display_get_registry(st.display);
    wl_registry_add_listener(st.registry, &reg_listener, &st);
    wl_display_roundtrip(st.display);
    wl_display_roundtrip(st.display); /* receive wl_output modes */

    if (st.vptr_mgr) {
        st.vptr = zwlr_virtual_pointer_manager_v1_create_virtual_pointer(st.vptr_mgr, st.seat);
    }
    setup_virtual_keyboard(&st);
    wl_display_roundtrip(st.display);

    st.tj = tjInitCompress();
    if (!st.tj) {
        fprintf(stderr, "skydive_wl: tjInitCompress failed\n");
        cleanup_state(&st);
        return 1;
    }

    char line[512];
    while (fgets(line, sizeof(line), stdin)) {
        size_t n = strlen(line);
        while (n > 0 && (line[n - 1] == '\n' || line[n - 1] == '\r')) line[--n] = '\0';
        if (n == 0) continue;

        if (strcmp(line, "PING") == 0) {
            poll_wayland_events(&st);
            printf("{\"ok\":true,\"w\":%u,\"h\":%u,\"scale\":%d,\"transform\":%d,\"output\":\"%s\",\"outputs\":%d,"
                   "\"geom_seq\":%" PRIu64 ",\"has_screencopy\":%s,\"has_pointer\":%s,\"has_keyboard\":%s}\n",
                   st.out_w, st.out_h, st.out_scale, st.out_transform, st.out_name, count_outputs(&st), st.geom_seq,
                   st.screencopy_mgr ? "true" : "false",
                   st.vptr ? "true" : "false",
                   st.vkbd ? "true" : "false");
            fflush(stdout);
        } else if (strncmp(line, "OUTPUT ", 7) == 0) {
            poll_wayland_events(&st);
            const char *want = line + 7;
            int found = -1;
            for (int i = 0; i < MAX_OUTPUTS; i++) {
                if (st.outputs[i].in_use && strcmp(st.outputs[i].name, want) == 0) {
                    found = i;
                    break;
                }
            }
            if (found < 0) {
                reply_error("output_not_found");
            } else {
                st.active_output = found;
                sync_active_output(&st);
                printf("{\"ok\":true,\"w\":%u,\"h\":%u,\"scale\":%d,\"transform\":%d,\"output\":\"%s\",\"outputs\":%d,\"geom_seq\":%" PRIu64 "}\n",
                       st.out_w, st.out_h, st.out_scale, st.out_transform, st.out_name, count_outputs(&st), st.geom_seq);
                fflush(stdout);
            }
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
            int x = 0, y = 0;
            if (st.vptr && sscanf(line + 5, "%d %d", &x, &y) == 2 && st.out_w > 0 && st.out_h > 0) {
                if (x < 0) x = 0;
                if (y < 0) y = 0;
                if ((uint32_t)x >= st.out_w) x = (int)st.out_w - 1;
                if ((uint32_t)y >= st.out_h) y = (int)st.out_h - 1;
                zwlr_virtual_pointer_v1_motion_absolute(st.vptr, (uint32_t)now_ms(),
                                                        (uint32_t)x, (uint32_t)y, st.out_w, st.out_h);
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
                zwlr_virtual_pointer_v1_button(st.vptr, (uint32_t)now_ms(), code,
                                               down ? WL_POINTER_BUTTON_STATE_PRESSED
                                                    : WL_POINTER_BUTTON_STATE_RELEASED);
                zwlr_virtual_pointer_v1_frame(st.vptr);
                wl_display_flush(st.display);
                printf("{\"ok\":true}\n");
                fflush(stdout);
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
                zwp_virtual_keyboard_v1_key(st.vkbd, (uint32_t)now_ms(), code,
                                            down ? WL_KEYBOARD_KEY_STATE_PRESSED
                                                 : WL_KEYBOARD_KEY_STATE_RELEASED);
                wl_display_flush(st.display);
                printf("{\"ok\":true}\n");
                fflush(stdout);
            } else {
                reply_error("key_failed");
            }
        } else if (strncmp(line, "MODS ", 5) == 0) {
            uint32_t dep = 0, lat = 0, loc = 0, grp = 0;
            if (st.vkbd && sscanf(line + 5, "%u %u %u %u", &dep, &lat, &loc, &grp) >= 1) {
                zwp_virtual_keyboard_v1_modifiers(st.vkbd, dep, lat, loc, grp);
                wl_display_flush(st.display);
                printf("{\"ok\":true}\n");
                fflush(stdout);
            } else {
                reply_error("mods_failed");
            }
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
