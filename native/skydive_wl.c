#define _GNU_SOURCE
#include <errno.h>
#include <fcntl.h>
#include <inttypes.h>
#include <linux/input-event-codes.h>
#include <math.h>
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
    struct wl_display *display;
    struct wl_registry *registry;
    struct wl_shm *shm;
    struct wl_seat *seat;
    struct wl_output *output;
    struct zwlr_screencopy_manager_v1 *screencopy_mgr;
    uint32_t screencopy_ver;
    struct zwlr_virtual_pointer_manager_v1 *vptr_mgr;
    struct zwlr_virtual_pointer_v1 *vptr;
    struct zwp_virtual_keyboard_manager_v1 *vkbd_mgr;
    struct zwp_virtual_keyboard_v1 *vkbd;

    uint32_t out_w;
    uint32_t out_h;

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

    /* Reused downscale / composite buffer + TurboJPEG handle */
    uint8_t *work_buf;
    size_t work_buf_cap;
    uint8_t *prev_buf;
    size_t prev_buf_cap;
    unsigned char *prev_jpeg;
    unsigned long prev_jpeg_size;
    uint32_t prev_w;
    uint32_t prev_h;
    uint32_t prev_format;
    int prev_quality;
    tjhandle tj;
} AppState;

/* ---------- wl_output listener ---------- */
static void out_geometry(void *d, struct wl_output *o, int32_t x, int32_t y,
                         int32_t pw, int32_t ph, int32_t sub, const char *mk,
                         const char *md, int32_t tr) {
    (void)d; (void)o; (void)x; (void)y; (void)pw; (void)ph;
    (void)sub; (void)mk; (void)md; (void)tr;
}
static void out_mode(void *d, struct wl_output *o, uint32_t flags,
                     int32_t w, int32_t h, int32_t refresh) {
    (void)o; (void)refresh;
    AppState *st = (AppState *)d;
    if (flags & WL_OUTPUT_MODE_CURRENT) {
        st->out_w = (uint32_t)w;
        st->out_h = (uint32_t)h;
    }
}
static void out_done(void *d, struct wl_output *o) { (void)d; (void)o; }
static void out_scale(void *d, struct wl_output *o, int32_t f) { (void)d; (void)o; (void)f; }
static void out_name(void *d, struct wl_output *o, const char *n) { (void)d; (void)o; (void)n; }
static void out_desc(void *d, struct wl_output *o, const char *s) { (void)d; (void)o; (void)s; }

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
    if (strcmp(iface, wl_shm_interface.name) == 0) {
        st->shm = wl_registry_bind(reg, id, &wl_shm_interface, 1);
    } else if (strcmp(iface, wl_seat_interface.name) == 0 && !st->seat) {
        st->seat = wl_registry_bind(reg, id, &wl_seat_interface, 1);
    } else if (strcmp(iface, wl_output_interface.name) == 0 && !st->output) {
        uint32_t v = ver < 4 ? ver : 4;
        st->output = wl_registry_bind(reg, id, &wl_output_interface, v);
        wl_output_add_listener(st->output, &output_listener, st);
    } else if (strcmp(iface, zwlr_screencopy_manager_v1_interface.name) == 0) {
        uint32_t v = ver < 3 ? ver : 3;
        st->screencopy_ver = v;
        st->screencopy_mgr = wl_registry_bind(reg, id, &zwlr_screencopy_manager_v1_interface, v);
    } else if (strcmp(iface, zwlr_virtual_pointer_manager_v1_interface.name) == 0) {
        uint32_t v = ver < 2 ? ver : 2;
        st->vptr_mgr = wl_registry_bind(reg, id, &zwlr_virtual_pointer_manager_v1_interface, v);
    } else if (strcmp(iface, zwp_virtual_keyboard_manager_v1_interface.name) == 0) {
        st->vkbd_mgr = wl_registry_bind(reg, id, &zwp_virtual_keyboard_manager_v1_interface, 1);
    }
}
static void reg_remove(void *d, struct wl_registry *reg, uint32_t id) {
    (void)d; (void)reg; (void)id;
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
    free_shm_buffer(st);
    size_t sz = (size_t)stride * (size_t)h;
    int fd = memfd_create("skydive-shm", MFD_CLOEXEC);
    if (fd < 0) return false;
    if (ftruncate(fd, (off_t)sz) < 0) { close(fd); return false; }
    void *data = mmap(NULL, sz, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
    if (data == MAP_FAILED) { close(fd); return false; }
    struct wl_shm_pool *pool = wl_shm_create_pool(st->shm, fd, (int32_t)sz);
    struct wl_buffer *buf = wl_shm_pool_create_buffer(pool, 0, (int32_t)w, (int32_t)h, (int32_t)stride, fmt);
    if (!buf) {
        wl_shm_pool_destroy(pool);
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
    size_t len = strlen(str) + 1;
    int fd = memfd_create("skydive-keymap", MFD_CLOEXEC);
    if (fd >= 0) {
        if (ftruncate(fd, (off_t)len) == 0 && write(fd, str, len) == (ssize_t)len) {
            lseek(fd, 0, SEEK_SET);
            zwp_virtual_keyboard_v1_keymap(st->vkbd, WL_KEYBOARD_KEYMAP_FORMAT_XKB_V1, fd, (uint32_t)len);
        }
        close(fd);
    }
    free(str);
    xkb_keymap_unref(km);
    xkb_context_unref(ctx);
    return true;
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

/* ---------- Capture + Downscale + Composite + TurboJPEG ---------- */
static void handle_capture(AppState *st, double scale, int quality, int cur_x, int cur_y, int overlay_cursor) {
    if (!st->screencopy_mgr || !st->output) {
        printf("{\"ok\":false,\"error\":\"no_screencopy\"}\n");
        fflush(stdout);
        return;
    }
    if (scale <= 0.05 || scale > 1.0) scale = 0.6667;
    if (quality < 10 || quality > 100) quality = 75;

    uint64_t t0 = now_us();
    uint64_t cap_epoch = epoch_ms();
    st->cap_done = false;
    st->cap_failed = false;
    st->cap_pending_copy = false;
    st->cap_flags = 0;

    struct zwlr_screencopy_frame_v1 *frame =
        zwlr_screencopy_manager_v1_capture_output(st->screencopy_mgr, overlay_cursor ? 1 : 0, st->output);
    zwlr_screencopy_frame_v1_add_listener(frame, &sc_listener, st);

    while (!st->cap_done && !st->cap_failed) {
        if (wl_display_dispatch(st->display) < 0) {
            st->cap_failed = true;
            break;
        }
    }
    zwlr_screencopy_frame_v1_destroy(frame);
    uint64_t t1 = now_us();

    if (st->cap_failed || !st->shm_data) {
        printf("{\"ok\":false,\"error\":\"capture_failed\"}\n");
        fflush(stdout);
        return;
    }

    uint32_t sw = st->buf_w;
    uint32_t sh = st->buf_h;
    uint32_t stride = st->buf_stride;
    bool y_inv = (st->cap_flags & ZWLR_SCREENCOPY_FRAME_V1_FLAGS_Y_INVERT) != 0;

    bool is_bgrx = (st->buf_format == WL_SHM_FORMAT_XRGB8888 || st->buf_format == WL_SHM_FORMAT_ARGB8888);
    int tj_pf = is_bgrx ? TJPF_BGRX : TJPF_RGBX;

    uint32_t dw = (uint32_t)(sw * scale + 0.5);
    uint32_t dh = (uint32_t)(sh * scale + 0.5);
    if (dw < 16) dw = 16;
    if (dh < 16) dh = 16;

    size_t need = (size_t)dw * (size_t)dh * 4;
    if (need > st->work_buf_cap) {
        uint8_t *nb = (uint8_t *)realloc(st->work_buf, need);
        if (!nb) {
            printf("{\"ok\":false,\"error\":\"oom\"}\n");
            fflush(stdout);
            return;
        }
        st->work_buf = nb;
        st->work_buf_cap = need;
    }

    const uint8_t *src = (const uint8_t *)st->shm_data;
    uint32_t *dst32 = (uint32_t *)st->work_buf;

    /* Fixed-point nearest/fast scale with y-invert handling */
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

    uint64_t fhash = fast_frame_hash(st->work_buf, need);

    /* Composite AI cursor in-band if requested */
    if (cur_x >= 0 && cur_y >= 0 && st->out_w > 0 && st->out_h > 0) {
        int scx = (int)((double)cur_x * dw / (double)st->out_w + 0.5);
        int scy = (int)((double)cur_y * dh / (double)st->out_h + 0.5);
        composite_cursor(st->work_buf, dw, dh, scx, scy, is_bgrx);
    }

    /* Compare exact encoder inputs, including the cursor. The sampled
       pre-cursor hash alone can miss small updates. */
    bool reuse_jpeg = st->prev_jpeg && st->prev_w == dw && st->prev_h == dh &&
        st->prev_format == (uint32_t)tj_pf && st->prev_quality == quality &&
        memcmp(st->work_buf, st->prev_buf, need) == 0;
    if (!reuse_jpeg) {
        unsigned char *jpeg = NULL;
        unsigned long size = 0;
        int rc = tjCompress2(st->tj, st->work_buf, (int)dw, 0, (int)dh, tj_pf,
                             &jpeg, &size, TJSAMP_420, quality, TJFLAG_FASTDCT);
        if (rc != 0 || !jpeg) {
            if (jpeg) tjFree(jpeg);
            printf("{\"ok\":false,\"error\":\"jpeg_failed\"}\n");
            fflush(stdout);
            return;
        }
        if (st->prev_jpeg) tjFree(st->prev_jpeg);
        st->prev_jpeg = jpeg;
        st->prev_jpeg_size = size;
        st->prev_w = dw;
        st->prev_h = dh;
        st->prev_format = tj_pf;
        st->prev_quality = quality;

        /* Keep the encoded pixels and recycle the old buffer on the next capture. */
        uint8_t *pixels = st->work_buf;
        size_t capacity = st->work_buf_cap;
        st->work_buf = st->prev_buf;
        st->work_buf_cap = st->prev_buf_cap;
        st->prev_buf = pixels;
        st->prev_buf_cap = capacity;
    }
    uint64_t t2 = now_us();
    unsigned long jpeg_size = st->prev_jpeg_size;
    printf("{\"ok\":true,\"w\":%u,\"h\":%u,\"src_w\":%u,\"src_h\":%u,\"out_w\":%u,\"out_h\":%u,"
           "\"ts_ms\":%" PRIu64 ",\"cap_ms\":%.2f,\"enc_ms\":%.2f,\"hash\":\"%016" PRIx64 "\",\"bytes\":%lu}\n",
           dw, dh, sw, sh, st->out_w, st->out_h,
           cap_epoch, (t1 - t0) / 1000.0, (t2 - t1) / 1000.0, fhash, jpeg_size);
    fwrite(st->prev_jpeg, 1, jpeg_size, stdout);
    fflush(stdout);
}

/* ---------- Native 1:1 Region Crop + TurboJPEG ---------- */
static void handle_capture_region(AppState *st, int rx, int ry, int rw, int rh, int quality, int cur_x, int cur_y, int overlay_cursor) {
    if (!st->screencopy_mgr || !st->output) {
        printf("{\"ok\":false,\"error\":\"no_screencopy\"}\n");
        fflush(stdout);
        return;
    }
    if (quality < 10 || quality > 100) quality = 85;

    uint64_t t0 = now_us();
    uint64_t cap_epoch = epoch_ms();
    st->cap_done = false;
    st->cap_failed = false;
    st->cap_pending_copy = false;
    st->cap_flags = 0;

    struct zwlr_screencopy_frame_v1 *frame =
        zwlr_screencopy_manager_v1_capture_output(st->screencopy_mgr, overlay_cursor ? 1 : 0, st->output);
    zwlr_screencopy_frame_v1_add_listener(frame, &sc_listener, st);

    while (!st->cap_done && !st->cap_failed) {
        if (wl_display_dispatch(st->display) < 0) {
            st->cap_failed = true;
            break;
        }
    }
    zwlr_screencopy_frame_v1_destroy(frame);
    uint64_t t1 = now_us();

    if (st->cap_failed || !st->shm_data) {
        printf("{\"ok\":false,\"error\":\"capture_failed\"}\n");
        fflush(stdout);
        return;
    }

    uint32_t sw = st->buf_w;
    uint32_t sh = st->buf_h;
    uint32_t stride = st->buf_stride;
    bool y_inv = (st->cap_flags & ZWLR_SCREENCOPY_FRAME_V1_FLAGS_Y_INVERT) != 0;
    bool is_bgrx = (st->buf_format == WL_SHM_FORMAT_XRGB8888 || st->buf_format == WL_SHM_FORMAT_ARGB8888);
    int tj_pf = is_bgrx ? TJPF_BGRX : TJPF_RGBX;

    if (rx < 0) rx = 0;
    if (ry < 0) ry = 0;
    if ((uint32_t)rx >= sw) rx = (int)sw - 1;
    if ((uint32_t)ry >= sh) ry = (int)sh - 1;
    if (rw < 16) rw = 16;
    if (rh < 16) rh = 16;
    if ((uint32_t)(rx + rw) > sw) rw = (int)sw - rx;
    if ((uint32_t)(ry + rh) > sh) rh = (int)sh - ry;

    uint32_t dw = (uint32_t)rw;
    uint32_t dh = (uint32_t)rh;
    size_t need = (size_t)dw * (size_t)dh * 4;
    if (need > st->work_buf_cap) {
        uint8_t *nb = (uint8_t *)realloc(st->work_buf, need);
        if (!nb) {
            printf("{\"ok\":false,\"error\":\"oom\"}\n");
            fflush(stdout);
            return;
        }
        st->work_buf = nb;
        st->work_buf_cap = need;
    }

    const uint8_t *src = (const uint8_t *)st->shm_data;
    for (uint32_t y = 0; y < dh; y++) {
        uint32_t sy = (uint32_t)ry + y;
        if (y_inv) sy = sh - 1 - sy;
        memcpy(st->work_buf + (size_t)y * dw * 4, src + (size_t)sy * stride + (size_t)rx * 4, (size_t)dw * 4);
    }

    uint64_t fhash = fast_frame_hash(st->work_buf, need);
    if (cur_x >= rx && cur_x < rx + (int)dw && cur_y >= ry && cur_y < ry + (int)dh) {
        composite_cursor(st->work_buf, dw, dh, cur_x - rx, cur_y - ry, is_bgrx);
    }

    unsigned char *jpeg_buf = NULL;
    unsigned long jpeg_size = 0;
    int rc = tjCompress2(st->tj, st->work_buf, (int)dw, 0, (int)dh, tj_pf,
                         &jpeg_buf, &jpeg_size, TJSAMP_420, quality, TJFLAG_FASTDCT);
    uint64_t t2 = now_us();

    if (rc != 0 || !jpeg_buf) {
        printf("{\"ok\":false,\"error\":\"jpeg_failed\"}\n");
        fflush(stdout);
        return;
    }

    printf("{\"ok\":true,\"w\":%u,\"h\":%u,\"rx\":%d,\"ry\":%d,\"src_w\":%u,\"src_h\":%u,\"out_w\":%u,\"out_h\":%u,"
           "\"ts_ms\":%" PRIu64 ",\"cap_ms\":%.2f,\"enc_ms\":%.2f,\"hash\":\"%016" PRIx64 "\",\"bytes\":%lu}\n",
           dw, dh, rx, ry, sw, sh, st->out_w, st->out_h,
           cap_epoch, (t1 - t0) / 1000.0, (t2 - t1) / 1000.0, fhash, jpeg_size);
    fwrite(jpeg_buf, 1, jpeg_size, stdout);
    fflush(stdout);
    tjFree(jpeg_buf);
}

int main(void) {
    AppState st;
    memset(&st, 0, sizeof(st));
    st.shm_fd = -1;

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

    char line[512];
    while (fgets(line, sizeof(line), stdin)) {
        /* Strip trailing newline */
        size_t n = strlen(line);
        while (n > 0 && (line[n - 1] == '\n' || line[n - 1] == '\r')) line[--n] = '\0';
        if (n == 0) continue;

        if (strcmp(line, "PING") == 0) {
            printf("{\"ok\":true,\"w\":%u,\"h\":%u,\"has_screencopy\":%s,\"has_pointer\":%s,\"has_keyboard\":%s}\n",
                   st.out_w, st.out_h,
                   st.screencopy_mgr ? "true" : "false",
                   st.vptr ? "true" : "false",
                   st.vkbd ? "true" : "false");
            fflush(stdout);
        } else if (strncmp(line, "CAP_REGION ", 11) == 0) {
            int rx = 0, ry = 0, rw = 640, rh = 360, quality = 85, cx = -1, cy = -1, ov = 0;
            sscanf(line + 11, "%d %d %d %d %d %d %d %d", &rx, &ry, &rw, &rh, &quality, &cx, &cy, &ov);
            handle_capture_region(&st, rx, ry, rw, rh, quality, cx, cy, ov);
        } else if (strncmp(line, "CAP", 3) == 0) {
            double scale = 0.6667;
            int quality = 75;
            int cx = -1, cy = -1, ov = 1;
            sscanf(line + 3, "%lf %d %d %d %d", &scale, &quality, &cx, &cy, &ov);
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
            } else {
                printf("{\"ok\":false,\"error\":\"move_failed\"}\n");
            }
            fflush(stdout);
        } else if (strncmp(line, "REL ", 4) == 0) {
            double dx = 0, dy = 0;
            if (st.vptr && sscanf(line + 4, "%lf %lf", &dx, &dy) == 2) {
                zwlr_virtual_pointer_v1_motion(st.vptr, (uint32_t)now_ms(),
                                               wl_fixed_from_double(dx), wl_fixed_from_double(dy));
                zwlr_virtual_pointer_v1_frame(st.vptr);
                wl_display_flush(st.display);
                printf("{\"ok\":true}\n");
            } else {
                printf("{\"ok\":false,\"error\":\"rel_failed\"}\n");
            }
            fflush(stdout);
        } else if (strncmp(line, "BTN ", 4) == 0) {
            uint32_t code = BTN_LEFT;
            int down = 0;
            char name[32] = {0};
            if (st.vptr && sscanf(line + 4, "%31s %d", name, &down) == 2) {
                if (strcmp(name, "left") == 0) code = BTN_LEFT;
                else if (strcmp(name, "right") == 0) code = BTN_RIGHT;
                else if (strcmp(name, "middle") == 0) code = BTN_MIDDLE;
                else code = (uint32_t)strtoul(name, NULL, 10);
                zwlr_virtual_pointer_v1_button(st.vptr, (uint32_t)now_ms(), code,
                                               down ? WL_POINTER_BUTTON_STATE_PRESSED
                                                    : WL_POINTER_BUTTON_STATE_RELEASED);
                zwlr_virtual_pointer_v1_frame(st.vptr);
                wl_display_flush(st.display);
                printf("{\"ok\":true}\n");
            } else {
                printf("{\"ok\":false,\"error\":\"btn_failed\"}\n");
            }
            fflush(stdout);
        } else if (strncmp(line, "SCROLL ", 7) == 0) {
            double dx = 0, dy = 0;
            if (st.vptr && sscanf(line + 7, "%lf %lf", &dx, &dy) == 2) {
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
            } else {
                printf("{\"ok\":false,\"error\":\"scroll_failed\"}\n");
            }
            fflush(stdout);
        } else if (strncmp(line, "KEY ", 4) == 0) {
            uint32_t code = 0;
            int down = 0;
            if (st.vkbd && sscanf(line + 4, "%u %d", &code, &down) == 2) {
                zwp_virtual_keyboard_v1_key(st.vkbd, (uint32_t)now_ms(), code,
                                            down ? WL_KEYBOARD_KEY_STATE_PRESSED
                                                 : WL_KEYBOARD_KEY_STATE_RELEASED);
                wl_display_flush(st.display);
                printf("{\"ok\":true}\n");
            } else {
                printf("{\"ok\":false,\"error\":\"key_failed\"}\n");
            }
            fflush(stdout);
        } else if (strncmp(line, "MODS ", 5) == 0) {
            uint32_t dep = 0, lat = 0, loc = 0, grp = 0;
            if (st.vkbd && sscanf(line + 5, "%u %u %u %u", &dep, &lat, &loc, &grp) >= 1) {
                zwp_virtual_keyboard_v1_modifiers(st.vkbd, dep, lat, loc, grp);
                wl_display_flush(st.display);
                printf("{\"ok\":true}\n");
            } else {
                printf("{\"ok\":false,\"error\":\"mods_failed\"}\n");
            }
            fflush(stdout);
        } else if (strcmp(line, "QUIT") == 0) {
            printf("{\"ok\":true}\n");
            fflush(stdout);
            break;
        } else {
            printf("{\"ok\":false,\"error\":\"unknown_cmd\"}\n");
            fflush(stdout);
        }
    }

    if (st.tj) tjDestroy(st.tj);
    free(st.work_buf);
    free(st.prev_buf);
    if (st.prev_jpeg) tjFree(st.prev_jpeg);
    free_shm_buffer(&st);
    if (st.vkbd) zwp_virtual_keyboard_v1_destroy(st.vkbd);
    if (st.vptr) zwlr_virtual_pointer_v1_destroy(st.vptr);
    if (st.display) wl_display_disconnect(st.display);
    return 0;
}
