CC ?= gcc
CFLAGS = -O3 -Wall -Wextra -Werror -I.
LIBS = -lwayland-client -lturbojpeg -lxkbcommon -lm

PROTO_SRCS = \
	gen/wlr-screencopy-unstable-v1-protocol.c \
	gen/wlr-virtual-pointer-unstable-v1-protocol.c \
	gen/virtual-keyboard-unstable-v1-protocol.c

all: skydive_wl

skydive_wl: skydive_wl.c $(PROTO_SRCS)
	$(CC) $(CFLAGS) skydive_wl.c $(PROTO_SRCS) -o skydive_wl $(LIBS)

clean:
	rm -f skydive_wl
