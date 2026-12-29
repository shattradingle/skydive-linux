/* Persistent C99 X11 MIT-SHM + libturbojpeg + XTest baseline for bench_vs_xvfb.py.
 *
 * Holds one Display connection, one XShmCreateImage shared-memory buffer, and one
 * TurboJPEG compressor across frames so X11 is benchmarked as a persistent C daemon
 * (apples-to-apples against native/seatbox_wl.c) in addition to stock CLI tools.
 *
 * Protocol (stdin lines -> stdout):
 *   CAP <quality>   -> "OK <nbytes>\n" followed by <nbytes> raw JPEG bytes
 *   CLICK <x> <y>   -> moves pointer and clicks button 1 via XTest, replies "OK\n"
 *   QUIT            -> detaches SHM cleanly and exits 0
 */
#define _POSIX_C_SOURCE 200809L

#include <X11/Xlib.h>
#include <X11/Xutil.h>
#include <X11/extensions/XShm.h>
#include <X11/extensions/XTest.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/ipc.h>
#include <sys/shm.h>
#include <turbojpeg.h>

static int tj_pixel_format_for_ximage(const XImage *img) {
    if (img->bits_per_pixel == 32) {
        if (img->red_mask == 0x00ff0000UL && img->green_mask == 0x0000ff00UL && img->blue_mask == 0x000000ffUL) {
            return TJPF_BGRX;
        }
        if (img->red_mask == 0x000000ffUL && img->green_mask == 0x0000ff00UL && img->blue_mask == 0x00ff0000UL) {
            return TJPF_RGBX;
        }
    }
    return TJPF_BGRX;
}

int main(void) {
    Display *dpy = XOpenDisplay(NULL);
    if (!dpy) {
        fprintf(stderr, "xshm_bench: XOpenDisplay failed\n");
        return 1;
    }

    int shm_major = 0, shm_minor = 0;
    Bool shm_pixmaps = False;
    if (!XShmQueryVersion(dpy, &shm_major, &shm_minor, &shm_pixmaps)) {
        fprintf(stderr, "xshm_bench: MIT-SHM unavailable\n");
        XCloseDisplay(dpy);
        return 2;
    }

    int xtest_ev = 0, xtest_err = 0, xtest_maj = 0, xtest_min = 0;
    Bool has_xtest = XTestQueryExtension(dpy, &xtest_ev, &xtest_err, &xtest_maj, &xtest_min);

    int screen = DefaultScreen(dpy);
    Window root = RootWindow(dpy, screen);
    int width = DisplayWidth(dpy, screen);
    int height = DisplayHeight(dpy, screen);

    XShmSegmentInfo shminfo;
    memset(&shminfo, 0, sizeof(shminfo));
    XImage *img = XShmCreateImage(
        dpy,
        DefaultVisual(dpy, screen),
        (unsigned int)DefaultDepth(dpy, screen),
        ZPixmap,
        NULL,
        &shminfo,
        (unsigned int)width,
        (unsigned int)height
    );
    if (!img) {
        fprintf(stderr, "xshm_bench: XShmCreateImage failed\n");
        XCloseDisplay(dpy);
        return 3;
    }

    size_t shm_bytes = (size_t)img->bytes_per_line * (size_t)img->height;
    shminfo.shmid = shmget(IPC_PRIVATE, shm_bytes, IPC_CREAT | 0600);
    if (shminfo.shmid < 0) {
        fprintf(stderr, "xshm_bench: shmget failed\n");
        XDestroyImage(img);
        XCloseDisplay(dpy);
        return 4;
    }

    shminfo.shmaddr = img->data = (char *)shmat(shminfo.shmid, NULL, 0);
    if (shminfo.shmaddr == (char *)-1) {
        fprintf(stderr, "xshm_bench: shmat failed\n");
        shmctl(shminfo.shmid, IPC_RMID, NULL);
        img->data = NULL;
        XDestroyImage(img);
        XCloseDisplay(dpy);
        return 5;
    }

    shminfo.readOnly = False;
    if (!XShmAttach(dpy, &shminfo)) {
        fprintf(stderr, "xshm_bench: XShmAttach failed\n");
        shmdt(shminfo.shmaddr);
        shmctl(shminfo.shmid, IPC_RMID, NULL);
        img->data = NULL;
        XDestroyImage(img);
        XCloseDisplay(dpy);
        return 6;
    }
    XSync(dpy, False);
    /* Mark segment for immediate kernel cleanup once detached or on exit. */
    shmctl(shminfo.shmid, IPC_RMID, NULL);

    tjhandle tj = tjInitCompress();
    if (!tj) {
        fprintf(stderr, "xshm_bench: tjInitCompress failed\n");
        XShmDetach(dpy, &shminfo);
        shmdt(shminfo.shmaddr);
        img->data = NULL;
        XDestroyImage(img);
        XCloseDisplay(dpy);
        return 7;
    }

    int tj_pf = tj_pixel_format_for_ximage(img);
    unsigned char *jpeg_buf = NULL;
    unsigned long jpeg_cap = tjBufSize(width, height, TJSAMP_420);
    jpeg_buf = tjAlloc((int)jpeg_cap);
    if (!jpeg_buf) {
        fprintf(stderr, "xshm_bench: tjAlloc failed\n");
        tjDestroy(tj);
        XShmDetach(dpy, &shminfo);
        shmdt(shminfo.shmaddr);
        img->data = NULL;
        XDestroyImage(img);
        XCloseDisplay(dpy);
        return 8;
    }

    char line[128];
    while (fgets(line, sizeof(line), stdin)) {
        int quality = 75;
        int x = 0, y = 0;
        if (strncmp(line, "CAP", 3) == 0) {
            if (sscanf(line + 3, "%d", &quality) != 1 || quality < 1 || quality > 100) {
                quality = 75;
            }
            if (!XShmGetImage(dpy, root, img, 0, 0, AllPlanes)) {
                fprintf(stdout, "ERR xshm_get_image_failed\n");
                fflush(stdout);
                continue;
            }
            unsigned long jpeg_size = jpeg_cap;
            int rc = tjCompress2(
                tj,
                (const unsigned char *)img->data,
                width,
                img->bytes_per_line,
                height,
                tj_pf,
                &jpeg_buf,
                &jpeg_size,
                TJSAMP_420,
                quality,
                TJFLAG_FASTDCT | TJFLAG_NOREALLOC
            );
            if (rc != 0) {
                fprintf(stdout, "ERR jpeg_failed\n");
                fflush(stdout);
                continue;
            }
            fprintf(stdout, "OK %lu\n", jpeg_size);
            if (fwrite(jpeg_buf, 1, jpeg_size, stdout) != jpeg_size) {
                break;
            }
            fflush(stdout);
        } else if (sscanf(line, "CLICK %d %d", &x, &y) == 2) {
            if (!has_xtest) {
                fprintf(stdout, "ERR xtest_unavailable\n");
                fflush(stdout);
                continue;
            }
            XTestFakeMotionEvent(dpy, -1, x, y, CurrentTime);
            XTestFakeButtonEvent(dpy, 1, True, CurrentTime);
            XTestFakeButtonEvent(dpy, 1, False, CurrentTime);
            XSync(dpy, False);
            fprintf(stdout, "OK\n");
            fflush(stdout);
        } else if (strncmp(line, "QUIT", 4) == 0) {
            break;
        } else {
            fprintf(stdout, "ERR unknown_cmd\n");
            fflush(stdout);
        }
    }

    tjFree(jpeg_buf);
    tjDestroy(tj);
    XShmDetach(dpy, &shminfo);
    XSync(dpy, False);
    shmdt(shminfo.shmaddr);
    img->data = NULL;
    XDestroyImage(img);
    XCloseDisplay(dpy);
    return 0;
}
