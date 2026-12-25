#define _GNU_SOURCE
#include <drm_fourcc.h>
#include <errno.h>
#include <fcntl.h>
#include <gbm.h>
#include <inttypes.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/resource.h>
#include <time.h>
#include <unistd.h>

#include <turbojpeg.h>
#include <wayland-client.h>

#include "gen/linux-dmabuf-unstable-v1-client-protocol.h"
#include "gen/wlr-screencopy-unstable-v1-client-protocol.h"

static uint64_t now_us(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000ULL + (uint64_t)ts.tv_nsec / 1000ULL;
}

static double cpu_ms(void) {
    struct rusage ru;
    getrusage(RUSAGE_SELF, &ru);
    return (double)ru.ru_utime.tv_sec * 1000.0 + (double)ru.ru_utime.tv_usec / 1000.0 +
           (double)ru.ru_stime.tv_sec * 1000.0 + (double)ru.ru_stime.tv_usec / 1000.0;
}

typedef struct {
    struct wl_display *dpy;
    struct wl_registry *reg;
    struct wl_output *out;
    struct zwlr_screencopy_manager_v1 *sc_mgr;
    struct zwp_linux_dmabuf_v1 *dmabuf;

    int drm_fd;
    struct gbm_device *gbm;
    struct gbm_bo *bo;
    struct wl_buffer *wl_buf;
    uint32_t bo_w, bo_h, bo_fmt, bo_stride;
    int bo_fd;

    bool got_dmabuf;
    uint32_t req_fmt, req_w, req_h;
    bool buffer_done;
    bool ready;
    bool failed;
} BenchState;

static void on_global(void *data, struct wl_registry *reg, uint32_t name,
                      const char *iface, uint32_t ver) {
    BenchState *st = (BenchState *)data;
    if (strcmp(iface, wl_output_interface.name) == 0 && !st->out) {
        st->out = wl_registry_bind(reg, name, &wl_output_interface, ver < 3 ? ver : 3);
    } else if (strcmp(iface, zwlr_screencopy_manager_v1_interface.name) == 0) {
        st->sc_mgr = wl_registry_bind(reg, name, &zwlr_screencopy_manager_v1_interface, ver < 3 ? ver : 3);
    } else if (strcmp(iface, zwp_linux_dmabuf_v1_interface.name) == 0) {
        uint32_t v = ver < 3 ? ver : 3;
        st->dmabuf = wl_registry_bind(reg, name, &zwp_linux_dmabuf_v1_interface, v);
    }
}
static void on_global_rm(void *d, struct wl_registry *r, uint32_t n) { (void)d; (void)r; (void)n; }
static const struct wl_registry_listener reg_l = { .global = on_global, .global_remove = on_global_rm };

static void on_buf(void *d, struct zwlr_screencopy_frame_v1 *f, uint32_t fmt, uint32_t w, uint32_t h, uint32_t s) {
    (void)d; (void)f; (void)fmt; (void)w; (void)h; (void)s;
}
static void on_flags(void *d, struct zwlr_screencopy_frame_v1 *f, uint32_t fl) { (void)d; (void)f; (void)fl; }
static void on_ready(void *d, struct zwlr_screencopy_frame_v1 *f, uint32_t sh, uint32_t sl, uint32_t ns) {
    (void)f; (void)sh; (void)sl; (void)ns;
    ((BenchState *)d)->ready = true;
}
static void on_failed(void *d, struct zwlr_screencopy_frame_v1 *f) {
    (void)f;
    ((BenchState *)d)->failed = true;
}
static void on_damage(void *d, struct zwlr_screencopy_frame_v1 *f, uint32_t x, uint32_t y, uint32_t w, uint32_t h) {
    (void)d; (void)f; (void)x; (void)y; (void)w; (void)h;
}
static void on_dmabuf(void *d, struct zwlr_screencopy_frame_v1 *f, uint32_t fmt, uint32_t w, uint32_t h) {
    (void)f;
    BenchState *st = (BenchState *)d;
    st->got_dmabuf = true;
    st->req_fmt = fmt;
    st->req_w = w;
    st->req_h = h;
}
static void on_buf_done(void *d, struct zwlr_screencopy_frame_v1 *f) {
    (void)f;
    ((BenchState *)d)->buffer_done = true;
}

static const struct zwlr_screencopy_frame_v1_listener frame_l = {
    .buffer = on_buf,
    .flags = on_flags,
    .ready = on_ready,
    .failed = on_failed,
    .damage = on_damage,
    .linux_dmabuf = on_dmabuf,
    .buffer_done = on_buf_done,
};

static bool ensure_bo(BenchState *st, uint32_t w, uint32_t h, uint32_t fmt) {
    if (st->bo && st->bo_w == w && st->bo_h == h && st->bo_fmt == fmt) return true;
    if (st->wl_buf) { wl_buffer_destroy(st->wl_buf); st->wl_buf = NULL; }
    if (st->bo_fd >= 0) { close(st->bo_fd); st->bo_fd = -1; }
    if (st->bo) { gbm_bo_destroy(st->bo); st->bo = NULL; }

    st->bo = gbm_bo_create(st->gbm, w, h, fmt, GBM_BO_USE_LINEAR | GBM_BO_USE_RENDERING);
    if (!st->bo) st->bo = gbm_bo_create(st->gbm, w, h, fmt, GBM_BO_USE_LINEAR);
    if (!st->bo) return false;
    st->bo_fd = gbm_bo_get_fd(st->bo);
    if (st->bo_fd < 0) return false;
    st->bo_stride = gbm_bo_get_stride(st->bo);
    uint64_t mod = gbm_bo_get_modifier(st->bo);

    struct zwp_linux_buffer_params_v1 *params = zwp_linux_dmabuf_v1_create_params(st->dmabuf);
    zwp_linux_buffer_params_v1_add(params, st->bo_fd, 0, 0, st->bo_stride, (uint32_t)(mod >> 32), (uint32_t)(mod & 0xffffffffU));
    st->wl_buf = zwp_linux_buffer_params_v1_create_immed(params, (int32_t)w, (int32_t)h, fmt, 0);
    zwp_linux_buffer_params_v1_destroy(params);
    if (!st->wl_buf) return false;
    st->bo_w = w;
    st->bo_h = h;
    st->bo_fmt = fmt;
    return true;
}

static int cmp_double(const void *a, const void *b) {
    double da = *(const double *)a, db = *(const double *)b;
    return (da > db) - (da < db);
}

int main(int argc, char **argv) {
    int n_frames = (argc > 1) ? atoi(argv[1]) : 200;
    if (n_frames < 5) n_frames = 5;

    BenchState st = {0};
    st.drm_fd = -1;
    st.bo_fd = -1;

    st.dpy = wl_display_connect(NULL);
    if (!st.dpy) { printf("{\"ok\":false,\"error\":\"wayland_connect_failed\"}\n"); return 1; }
    st.reg = wl_display_get_registry(st.dpy);
    wl_registry_add_listener(st.reg, &reg_l, &st);
    wl_display_roundtrip(st.dpy);
    if (!st.out || !st.sc_mgr || !st.dmabuf) {
        printf("{\"ok\":false,\"error\":\"missing_dmabuf_or_screencopy\"}\n");
        return 1;
    }

    st.drm_fd = open("/dev/dri/renderD128", O_RDWR | O_CLOEXEC);
    if (st.drm_fd < 0) { printf("{\"ok\":false,\"error\":\"renderD128_open_failed\"}\n"); return 1; }
    st.gbm = gbm_create_device(st.drm_fd);
    if (!st.gbm) { printf("{\"ok\":false,\"error\":\"gbm_create_device_failed\"}\n"); return 1; }

    tjhandle tj = tjInitCompress();
    unsigned char *jpg = NULL;
    unsigned long jpg_sz = 0;

    double *tot_ms = calloc((size_t)n_frames, sizeof(double));
    double *cap_ms = calloc((size_t)n_frames, sizeof(double));
    double *enc_ms = calloc((size_t)n_frames, sizeof(double));
    int ok_count = 0, fail_count = 0;

    double cpu0 = cpu_ms();
    uint64_t wall0 = now_us();

    for (int i = 0; i < n_frames; i++) {
        uint64_t t0 = now_us();
        st.got_dmabuf = false;
        st.buffer_done = false;
        st.ready = false;
        st.failed = false;

        struct zwlr_screencopy_frame_v1 *fr = zwlr_screencopy_manager_v1_capture_output(st.sc_mgr, 0, st.out);
        zwlr_screencopy_frame_v1_add_listener(fr, &frame_l, &st);
        while (!st.buffer_done && !st.failed) {
            if (wl_display_dispatch(st.dpy) < 0) { st.failed = true; break; }
        }
        if (st.failed || !st.got_dmabuf || !ensure_bo(&st, st.req_w, st.req_h, st.req_fmt)) {
            zwlr_screencopy_frame_v1_destroy(fr);
            fail_count++;
            continue;
        }
        zwlr_screencopy_frame_v1_copy(fr, st.wl_buf);
        while (!st.ready && !st.failed) {
            if (wl_display_dispatch(st.dpy) < 0) { st.failed = true; break; }
        }
        zwlr_screencopy_frame_v1_destroy(fr);
        if (st.failed) { fail_count++; continue; }
        uint64_t t1 = now_us();

        uint32_t map_stride = 0;
        void *map_data = NULL;
        void *ptr = gbm_bo_map(st.bo, 0, 0, st.bo_w, st.bo_h, GBM_BO_TRANSFER_READ, &map_stride, &map_data);
        if (!ptr) { fail_count++; continue; }
        int pf = (st.bo_fmt == DRM_FORMAT_XBGR8888 || st.bo_fmt == DRM_FORMAT_ABGR8888) ? TJPF_RGBX : TJPF_BGRX;
        int rc = tjCompress2(tj, (const unsigned char *)ptr, (int)st.bo_w, (int)map_stride, (int)st.bo_h,
                             pf, &jpg, &jpg_sz, TJSAMP_420, 80, TJFLAG_FASTDCT);
        gbm_bo_unmap(st.bo, map_data);
        if (rc != 0) { fail_count++; continue; }
        uint64_t t2 = now_us();

        cap_ms[ok_count] = (double)(t1 - t0) / 1000.0;
        enc_ms[ok_count] = (double)(t2 - t1) / 1000.0;
        tot_ms[ok_count] = (double)(t2 - t0) / 1000.0;
        ok_count++;
    }

    double wall_ms = (double)(now_us() - wall0) / 1000.0;
    double cpu_used_ms = cpu_ms() - cpu0;
    double cpu_pct = wall_ms > 0.0 ? (cpu_used_ms / wall_ms) * 100.0 : 0.0;

    if (ok_count == 0) {
        printf("{\"ok\":false,\"error\":\"dmabuf_zero_frames\",\"fail_count\":%d}\n", fail_count);
    } else {
        qsort(tot_ms, (size_t)ok_count, sizeof(double), cmp_double);
        qsort(cap_ms, (size_t)ok_count, sizeof(double), cmp_double);
        qsort(enc_ms, (size_t)ok_count, sizeof(double), cmp_double);
        int p50i = ok_count / 2;
        int p95i = (int)((double)(ok_count - 1) * 0.95);
        printf("{\"ok\":true,\"frames\":%d,\"fail_count\":%d,\"w\":%u,\"h\":%u,\"bytes\":%lu,"
               "\"p50_ms\":%.3f,\"p95_ms\":%.3f,\"cap_p50_ms\":%.3f,\"enc_p50_ms\":%.3f,"
               "\"wall_ms\":%.2f,\"cpu_ms\":%.2f,\"cpu_pct\":%.2f}\n",
               ok_count, fail_count, st.bo_w, st.bo_h, jpg_sz,
               tot_ms[p50i], tot_ms[p95i], cap_ms[p50i], enc_ms[p50i],
               wall_ms, cpu_used_ms, cpu_pct);
    }

    if (jpg) tjFree(jpg);
    tjDestroy(tj);
    free(tot_ms); free(cap_ms); free(enc_ms);
    if (st.wl_buf) wl_buffer_destroy(st.wl_buf);
    if (st.bo_fd >= 0) close(st.bo_fd);
    if (st.bo) gbm_bo_destroy(st.bo);
    if (st.gbm) gbm_device_destroy(st.gbm);
    if (st.drm_fd >= 0) close(st.drm_fd);
    if (st.dmabuf) zwp_linux_dmabuf_v1_destroy(st.dmabuf);
    if (st.sc_mgr) zwlr_screencopy_manager_v1_destroy(st.sc_mgr);
    if (st.out) wl_output_destroy(st.out);
    if (st.reg) wl_registry_destroy(st.reg);
    if (st.dpy) wl_display_disconnect(st.dpy);
    return ok_count > 0 ? 0 : 1;
}
