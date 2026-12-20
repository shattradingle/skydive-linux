CC ?= gcc
WAYLAND_SCANNER ?= wayland-scanner
CFLAGS = -O3 -Wall -Wextra -Werror -I.
LIBS = -lwayland-client -lturbojpeg -lxkbcommon -lm

PROTOS = \
	wlr-screencopy-unstable-v1 \
	wlr-virtual-pointer-unstable-v1 \
	virtual-keyboard-unstable-v1

PROTO_HDRS = $(patsubst %,gen/%-client-protocol.h,$(PROTOS))
PROTO_SRCS = $(patsubst %,gen/%-protocol.c,$(PROTOS))

.PHONY: all clean

all: skydive_wl

gen:
	mkdir -p gen

gen/%-client-protocol.h: protocols/%.xml | gen
	$(WAYLAND_SCANNER) client-header $< $@.tmp && mv -f $@.tmp $@

gen/%-protocol.c: protocols/%.xml | gen
	$(WAYLAND_SCANNER) private-code $< $@.tmp && mv -f $@.tmp $@

skydive_wl: skydive_wl.c $(PROTO_HDRS) $(PROTO_SRCS)
	$(CC) $(CFLAGS) skydive_wl.c $(PROTO_SRCS) -o $@.tmp $(LIBS) && mv -f $@.tmp $@

clean:
	rm -rf skydive_wl skydive_wl.tmp gen
