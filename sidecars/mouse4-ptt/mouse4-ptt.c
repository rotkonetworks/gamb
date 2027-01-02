/* Zero-grab XInput2 Mouse4 (button 8) push-to-talk daemon for gamb and agy.
 *
 * Subscribes to XI_RawButtonPress / XI_RawButtonRelease on the root window
 * without grabbing button 8, so browsers and other apps keep native Back/Mouse4
 * behavior. Only injects keys when the focused terminal window's foreground
 * process group is `gamb` (Ctrl+T) or `agy` (F5 press / release).
 *
 * Build:
 *   gcc -O2 -Wall -Wextra -o mouse4-ptt mouse4-ptt.c -lX11 -lXi -lXtst
 */

#define _POSIX_C_SOURCE 200809L

#include <ctype.h>
#include <dirent.h>
#include <errno.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

#include <X11/Xatom.h>
#include <X11/Xlib.h>
#include <X11/extensions/XI2.h>
#include <X11/extensions/XInput2.h>
#include <X11/extensions/XTest.h>
#include <X11/keysym.h>

#define MOUSE4_BUTTON 8
#define AGY_MIN_HOLD_MS 120

enum target_kind {
    TARGET_NONE = 0,
    TARGET_GAMB = 1,
    TARGET_AGY = 2,
};

struct probe_info {
    Window win;
    unsigned long wm_pid;
    long tpgid;
    char comm[64];
    enum target_kind target;
};

static int ignore_x_error(Display *dpy, XErrorEvent *ev) {
    (void)dpy;
    (void)ev;
    return 0;
}

static uint64_t monotonic_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000ULL + (uint64_t)(ts.tv_nsec / 1000000L);
}

static void sleep_ms(uint64_t ms) {
    struct timespec ts;
    ts.tv_sec = (time_t)(ms / 1000ULL);
    ts.tv_nsec = (long)((ms % 1000ULL) * 1000000ULL);
    while (nanosleep(&ts, &ts) == -1 && errno == EINTR) {
    }
}

static const char *target_name(enum target_kind t) {
    switch (t) {
    case TARGET_GAMB:
        return "gamb";
    case TARGET_AGY:
        return "agy";
    default:
        return "none";
    }
}

static int read_comm(long pid, char *out, size_t cap) {
    char path[64];
    if (pid <= 0 || cap == 0) {
        return -1;
    }
    snprintf(path, sizeof(path), "/proc/%ld/comm", pid);
    FILE *f = fopen(path, "r");
    if (!f) {
        return -1;
    }
    if (!fgets(out, (int)cap, f)) {
        fclose(f);
        return -1;
    }
    fclose(f);
    size_t len = strlen(out);
    while (len > 0 && (out[len - 1] == '\n' || out[len - 1] == '\r')) {
        out[--len] = '\0';
    }
    return 0;
}

/* Parse /proc/<pid>/stat past the last ") " to read ppid (field 2), pgrp (field 3),
 * and tpgid (field 6) relative to the start of the post-comm fields.
 */
static int read_proc_stat_ids(long pid, long *out_ppid, long *out_pgrp, long *out_tpgid) {
    char path[64];
    char buf[512];
    snprintf(path, sizeof(path), "/proc/%ld/stat", pid);
    FILE *f = fopen(path, "r");
    if (!f) {
        return -1;
    }
    if (!fgets(buf, sizeof(buf), f)) {
        fclose(f);
        return -1;
    }
    fclose(f);
    char *rparen = strrchr(buf, ')');
    if (!rparen || rparen[1] != ' ') {
        return -1;
    }
    char state = 0;
    long ppid = -1, pgrp = -1, session = -1, tty_nr = -1, tpgid = -1;
    if (sscanf(rparen + 2, "%c %ld %ld %ld %ld %ld",
               &state, &ppid, &pgrp, &session, &tty_nr, &tpgid) != 6) {
        return -1;
    }
    if (out_ppid) *out_ppid = ppid;
    if (out_pgrp) *out_pgrp = pgrp;
    if (out_tpgid) *out_tpgid = tpgid;
    return 0;
}

static enum target_kind classify_comm(const char *comm) {
    if (strcmp(comm, "gamb") == 0) {
        return TARGET_GAMB;
    }
    if (strcmp(comm, "agy") == 0) {
        return TARGET_AGY;
    }
    return TARGET_NONE;
}

static int is_digits(const char *s) {
    if (!s || !*s) {
        return 0;
    }
    for (; *s; ++s) {
        if (!isdigit((unsigned char)*s)) {
            return 0;
        }
    }
    return 1;
}

static void find_comm_for_pgrp(long tpgid, char *out, size_t cap) {
    if (read_comm(tpgid, out, cap) == 0 && out[0] != '\0') {
        return;
    }
    out[0] = '\0';
    DIR *dir = opendir("/proc");
    if (!dir) {
        return;
    }
    struct dirent *ent;
    while ((ent = readdir(dir)) != NULL) {
        if (!is_digits(ent->d_name)) {
            continue;
        }
        long pid = strtol(ent->d_name, NULL, 10);
        long pgrp = -1;
        if (read_proc_stat_ids(pid, NULL, &pgrp, NULL) == 0 && pgrp == tpgid) {
            if (read_comm(pid, out, cap) == 0 && out[0] != '\0') {
                if (classify_comm(out) != TARGET_NONE) {
                    break;
                }
            }
        }
    }
    closedir(dir);
}

static Window get_active_window(Display *dpy) {
    Atom active_atom = XInternAtom(dpy, "_NET_ACTIVE_WINDOW", False);
    Atom actual_type = None;
    int actual_format = 0;
    unsigned long nitems = 0, bytes_after = 0;
    unsigned char *prop = NULL;
    Window win = None;

    if (XGetWindowProperty(dpy, DefaultRootWindow(dpy), active_atom, 0, 1, False,
                           XA_WINDOW, &actual_type, &actual_format,
                           &nitems, &bytes_after, &prop) == Success && prop) {
        if (actual_format == 32 && nitems >= 1) {
            win = *(Window *)prop;
        }
        XFree(prop);
    }
    if (win == None || win == DefaultRootWindow(dpy)) {
        int revert = 0;
        XGetInputFocus(dpy, &win, &revert);
    }
    return win;
}

static unsigned long get_window_pid(Display *dpy, Window win) {
    if (win == None || win == PointerRoot || win == DefaultRootWindow(dpy)) {
        return 0;
    }
    Atom pid_atom = XInternAtom(dpy, "_NET_WM_PID", False);
    Atom actual_type = None;
    int actual_format = 0;
    unsigned long nitems = 0, bytes_after = 0;
    unsigned char *prop = NULL;
    unsigned long pid = 0;

    if (XGetWindowProperty(dpy, win, pid_atom, 0, 1, False,
                           XA_CARDINAL, &actual_type, &actual_format,
                           &nitems, &bytes_after, &prop) == Success && prop) {
        if (actual_format == 32 && nitems >= 1) {
            pid = *(unsigned long *)prop;
        }
        XFree(prop);
    }
    return pid;
}

static struct probe_info detect_focused_target(Display *dpy) {
    struct probe_info info;
    memset(&info, 0, sizeof(info));
    info.tpgid = -1;
    info.win = get_active_window(dpy);
    info.wm_pid = get_window_pid(dpy, info.win);
    if (info.wm_pid == 0) {
        return info;
    }

    /* Check if the window PID itself is gamb/agy. */
    char direct_comm[64] = {0};
    if (read_comm((long)info.wm_pid, direct_comm, sizeof(direct_comm)) == 0) {
        enum target_kind direct = classify_comm(direct_comm);
        if (direct != TARGET_NONE) {
            info.tpgid = (long)info.wm_pid;
            snprintf(info.comm, sizeof(info.comm), "%s", direct_comm);
            info.target = direct;
            return info;
        }
    }

    /* Scan direct children (terminal's shell) for their PTY foreground tpgid. */
    DIR *dir = opendir("/proc");
    if (!dir) {
        return info;
    }
    struct dirent *ent;
    while ((ent = readdir(dir)) != NULL) {
        if (!is_digits(ent->d_name)) {
            continue;
        }
        long pid = strtol(ent->d_name, NULL, 10);
        long ppid = -1, pgrp = -1, tpgid = -1;
        if (read_proc_stat_ids(pid, &ppid, &pgrp, &tpgid) != 0) {
            continue;
        }
        if ((unsigned long)ppid != info.wm_pid || tpgid <= 0) {
            continue;
        }
        char comm[64] = {0};
        find_comm_for_pgrp(tpgid, comm, sizeof(comm));
        info.tpgid = tpgid;
        snprintf(info.comm, sizeof(info.comm), "%s", comm);
        info.target = classify_comm(comm);
        if (info.target != TARGET_NONE) {
            break;
        }
    }
    closedir(dir);
    return info;
}

static void send_ctrl_t(Display *dpy) {
    KeyCode ctrl = XKeysymToKeycode(dpy, XK_Control_L);
    KeyCode key_t = XKeysymToKeycode(dpy, XK_t);
    if (!ctrl || !key_t) {
        return;
    }
    XTestFakeKeyEvent(dpy, ctrl, True, CurrentTime);
    XTestFakeKeyEvent(dpy, key_t, True, CurrentTime);
    XTestFakeKeyEvent(dpy, key_t, False, CurrentTime);
    XTestFakeKeyEvent(dpy, ctrl, False, CurrentTime);
    XFlush(dpy);
}

static void send_f5(Display *dpy) {
    KeyCode f5 = XKeysymToKeycode(dpy, XK_F5);
    if (!f5) {
        return;
    }
    XTestFakeKeyEvent(dpy, f5, True, CurrentTime);
    XTestFakeKeyEvent(dpy, f5, False, CurrentTime);
    XFlush(dpy);
}

int main(int argc, char **argv) {
    int probe = 0;
    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "--probe") == 0) {
            probe = 1;
        } else {
            fprintf(stderr, "usage: %s [--probe]\n", argv[0]);
            return 2;
        }
    }

    Display *dpy = XOpenDisplay(NULL);
    if (!dpy) {
        fprintf(stderr, "mouse4-ptt: cannot open X display\n");
        return 1;
    }
    XSetErrorHandler(ignore_x_error);

    if (probe) {
        struct probe_info info = detect_focused_target(dpy);
        printf("win=0x%lx wm_pid=%lu tpgid=%ld comm=%s target=%s\n",
               (unsigned long)info.win, info.wm_pid, info.tpgid,
               info.comm[0] ? info.comm : "?", target_name(info.target));
        XCloseDisplay(dpy);
        return 0;
    }

    int xi_opcode = 0, event = 0, error = 0;
    if (!XQueryExtension(dpy, "XInputExtension", &xi_opcode, &event, &error)) {
        fprintf(stderr, "mouse4-ptt: XInputExtension unavailable\n");
        XCloseDisplay(dpy);
        return 1;
    }

    int major = 2, minor = 0;
    if (XIQueryVersion(dpy, &major, &minor) != Success) {
        fprintf(stderr, "mouse4-ptt: XInput2 unavailable\n");
        XCloseDisplay(dpy);
        return 1;
    }

    unsigned char mask_bytes[XIMaskLen(XI_LASTEVENT)];
    memset(mask_bytes, 0, sizeof(mask_bytes));
    XISetMask(mask_bytes, XI_RawButtonPress);
    XISetMask(mask_bytes, XI_RawButtonRelease);

    XIEventMask evmask;
    evmask.deviceid = XIAllMasterDevices;
    evmask.mask_len = sizeof(mask_bytes);
    evmask.mask = mask_bytes;

    if (XISelectEvents(dpy, DefaultRootWindow(dpy), &evmask, 1) != Success) {
        fprintf(stderr, "mouse4-ptt: XISelectEvents failed\n");
        XCloseDisplay(dpy);
        return 1;
    }
    XFlush(dpy);

    int mouse4_held = 0;
    int agy_ptt_active = 0;
    uint64_t press_ms = 0;

    for (;;) {
        XEvent ev;
        XNextEvent(dpy, &ev);
        XGenericEventCookie *cookie = &ev.xcookie;
        if (cookie->type != GenericEvent || cookie->extension != xi_opcode) {
            continue;
        }
        if (!XGetEventData(dpy, cookie)) {
            continue;
        }
        if (cookie->evtype == XI_RawButtonPress) {
            XIRawEvent *raw = (XIRawEvent *)cookie->data;
            if (raw->detail == MOUSE4_BUTTON && !mouse4_held) {
                mouse4_held = 1;
                struct probe_info info = detect_focused_target(dpy);
                if (info.target == TARGET_GAMB) {
                    send_ctrl_t(dpy);
                } else if (info.target == TARGET_AGY) {
                    send_f5(dpy);
                    agy_ptt_active = 1;
                    press_ms = monotonic_ms();
                }
            }
        } else if (cookie->evtype == XI_RawButtonRelease) {
            XIRawEvent *raw = (XIRawEvent *)cookie->data;
            if (raw->detail == MOUSE4_BUTTON) {
                mouse4_held = 0;
                if (agy_ptt_active) {
                    agy_ptt_active = 0;
                    uint64_t elapsed = monotonic_ms() - press_ms;
                    if (elapsed < AGY_MIN_HOLD_MS) {
                        sleep_ms(AGY_MIN_HOLD_MS - elapsed);
                    }
                    send_f5(dpy);
                }
            }
        }
        XFreeEventData(dpy, cookie);
    }
}
