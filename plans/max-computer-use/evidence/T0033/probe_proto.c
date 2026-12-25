#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <wayland-client.h>

typedef struct {
    int has_ext_image_copy;
    uint32_t ext_image_copy_ver;
    int has_linux_dmabuf;
    uint32_t linux_dmabuf_ver;
    int has_wlr_screencopy;
    uint32_t wlr_screencopy_ver;
    int has_ext_output_source;
    uint32_t ext_output_source_ver;
    int total_globals;
} ProbeState;

static void on_global(void *data, struct wl_registry *reg, uint32_t name,
                      const char *iface, uint32_t version) {
    (void)reg;
    (void)name;
    ProbeState *st = (ProbeState *)data;
    st->total_globals++;
    if (strcmp(iface, "ext_image_copy_capture_manager_v1") == 0) {
        st->has_ext_image_copy = 1;
        st->ext_image_copy_ver = version;
    } else if (strcmp(iface, "zwp_linux_dmabuf_v1") == 0) {
        st->has_linux_dmabuf = 1;
        st->linux_dmabuf_ver = version;
    } else if (strcmp(iface, "zwlr_screencopy_manager_v1") == 0) {
        st->has_wlr_screencopy = 1;
        st->wlr_screencopy_ver = version;
    } else if (strcmp(iface, "ext_output_image_capture_source_manager_v1") == 0) {
        st->has_ext_output_source = 1;
        st->ext_output_source_ver = version;
    }
}

static void on_global_remove(void *data, struct wl_registry *reg, uint32_t name) {
    (void)data;
    (void)reg;
    (void)name;
}

static const struct wl_registry_listener reg_listener = {
    .global = on_global,
    .global_remove = on_global_remove,
};

int main(int argc, char **argv) {
    int simulate_missing_ext = (argc > 1 && strcmp(argv[1], "--simulate-missing-ext") == 0);
    struct wl_display *dpy = wl_display_connect(NULL);
    if (!dpy) {
        fprintf(stderr, "wayland_connect_failed\n");
        return 2;
    }
    ProbeState st = {0};
    struct wl_registry *reg = wl_display_get_registry(dpy);
    wl_registry_add_listener(reg, &reg_listener, &st);
    wl_display_roundtrip(dpy);

    if (simulate_missing_ext) {
        st.has_ext_image_copy = 0;
        st.ext_image_copy_ver = 0;
    }

    const char *ext_status = st.has_ext_image_copy ? "supported" : "unsupported";
    const char *fallback = st.has_wlr_screencopy ? "wlr_screencopy_shm" : "none";
    printf("{\"ok\":true,\"total_globals\":%d,"
           "\"ext_image_copy_capture_v1\":{\"status\":\"%s\",\"version\":%u},"
           "\"ext_output_image_capture_source_v1\":{\"supported\":%s,\"version\":%u},"
           "\"zwp_linux_dmabuf_v1\":{\"supported\":%s,\"version\":%u},"
           "\"zwlr_screencopy_manager_v1\":{\"supported\":%s,\"version\":%u,\"copy_with_damage\":%s},"
           "\"selected_fallback\":\"%s\"}\n",
           st.total_globals,
           ext_status, st.ext_image_copy_ver,
           st.has_ext_output_source ? "true" : "false", st.ext_output_source_ver,
           st.has_linux_dmabuf ? "true" : "false", st.linux_dmabuf_ver,
           st.has_wlr_screencopy ? "true" : "false", st.wlr_screencopy_ver,
           st.wlr_screencopy_ver >= 2 ? "true" : "false",
           fallback);

    wl_registry_destroy(reg);
    wl_display_disconnect(dpy);
    return 0;
}
