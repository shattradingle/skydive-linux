CC ?= gcc
WAYLAND_SCANNER ?= wayland-scanner
CFLAGS = -O3 -Wall -Wextra -Werror -I.
ASAN_CFLAGS = -O1 -g -fno-omit-frame-pointer -Wall -Wextra -Werror -fsanitize=address,undefined -fno-sanitize-recover=all -I.
LIBS = -lwayland-client -lturbojpeg -lxkbcommon -lm

PROTOS = \
	wlr-screencopy-unstable-v1 \
	wlr-virtual-pointer-unstable-v1 \
	virtual-keyboard-unstable-v1 \
	xdg-output-unstable-v1

PROTO_HDRS = $(patsubst %,gen/%-client-protocol.h,$(PROTOS))
PROTO_SRCS = $(patsubst %,gen/%-protocol.c,$(PROTOS))

.PHONY: all asan clean

all: skydive_wl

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

clean:
	rm -rf skydive_wl skydive_wl.tmp skydive_wl_asan skydive_wl_asan.tmp gen
