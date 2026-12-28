CC ?= gcc
WAYLAND_SCANNER ?= wayland-scanner
CFLAGS = -O3 -Wall -Wextra -Werror -I.
ASAN_CFLAGS = -O1 -g -fno-omit-frame-pointer -Wall -Wextra -Werror -fsanitize=address,undefined -fno-sanitize-recover=all -I.
LIBS = -lwayland-client -lturbojpeg -lxkbcommon -lm -lrt
OVERLAY_LIBS = -lwayland-client -lcairo -lm

PROTOS = \
	wlr-screencopy-unstable-v1 \
	wlr-virtual-pointer-unstable-v1 \
	virtual-keyboard-unstable-v1 \
	xdg-output-unstable-v1

OVERLAY_PROTOS = \
	xdg-shell \
	wlr-layer-shell-unstable-v1

PROTO_HDRS = $(patsubst %,gen/%-client-protocol.h,$(PROTOS))
PROTO_SRCS = $(patsubst %,gen/%-protocol.c,$(PROTOS))

OVERLAY_HDRS = $(patsubst %,gen/%-client-protocol.h,$(OVERLAY_PROTOS))
OVERLAY_SRCS = $(patsubst %,gen/%-protocol.c,$(OVERLAY_PROTOS))

HAS_CAIRO := $(shell pkg-config --exists cairo 2>/dev/null && echo 1 || echo 0)
ALL_TARGETS = skydive_wl
ifneq ($(wildcard skydive_overlay.c),)
ifeq ($(HAS_CAIRO),1)
ALL_TARGETS += skydive_overlay
endif
endif

.PHONY: all overlay asan clean

all: $(ALL_TARGETS)

overlay: skydive_overlay

asan: skydive_wl_asan

gen:
	mkdir -p gen

gen/%-client-protocol.h: protocols/%.xml | gen
	$(WAYLAND_SCANNER) client-header $< $@.tmp && mv -f $@.tmp $@

gen/%-protocol.c: protocols/%.xml | gen
	$(WAYLAND_SCANNER) private-code $< $@.tmp && mv -f $@.tmp $@

skydive_wl: skydive_wl.c $(PROTO_HDRS) $(PROTO_SRCS)
	$(CC) $(CFLAGS) skydive_wl.c $(PROTO_SRCS) -o $@.tmp $(LIBS) && mv -f $@.tmp $@

skydive_wl_asan: skydive_wl.c $(PROTO_HDRS) $(PROTO_SRCS)
	$(CC) $(ASAN_CFLAGS) skydive_wl.c $(PROTO_SRCS) -o $@.tmp $(LIBS) && mv -f $@.tmp $@

skydive_overlay: skydive_overlay.c $(OVERLAY_HDRS) $(OVERLAY_SRCS)
	$(CC) $(CFLAGS) skydive_overlay.c $(OVERLAY_SRCS) -o $@.tmp $(OVERLAY_LIBS) && mv -f $@.tmp $@

clean:
	rm -rf skydive_wl skydive_wl.tmp skydive_wl_asan skydive_wl_asan.tmp skydive_overlay skydive_overlay.tmp gen
