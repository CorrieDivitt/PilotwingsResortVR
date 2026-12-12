/* VR F3 eyetest: diagnostic hook on the game's stereo-camera function
 *   f_002b821c(r0 = camera struct 0x30d180, r1 = proj0 (4x4 float32 row-major), r2 = view0 (3x4 float32 row-major,
 *              rows = right/up/back, translation at +0x0c/+0x1c/+0x2c), r3 = proj1, [sp] = view1).
 * Only calls with r14 == 0x2aa9a8 (the BL address in f_002aa7d8) are looked at; the other caller (0x112538) is left alone.
 * Everything is off unless a switch is set (environment variables):
 *   PWR_VR_EYETEST=<float>  after the call, add the value to view0[0][3] (byte +0x0c of r2): a sideways eye shift.
 *   PWR_VR_YAW=<degrees>    after the call, rotate BOTH views by the yaw (positive = turn left).
 *   PWR_VR_FOVK=<k>         after the call, multiply rows 0 and 1 of BOTH projections by 1/k (k>1 = wider view).
 *   PWR_VR_FILTER=main|all  main (default): apply only when byte [0x30cf84] == 1; all: every call from 0x2aa9a8.
 * Once per second, when any switch is set, a log line gives call counts and the projection values seen. */
#include "cpu.h"
#include "runtime.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

/* VR F3 eyetest */
#define EYETEST_CALLER_LR 0x002aa9a8u
#define ET_FLAG_ADDR 0x0030cf84u
static int et_state = -1;   /* -1 unread, 0 off, 1 on */
static int et_has_shift, et_has_yaw, et_has_fov, et_filter_all;
static float et_off, et_yaw_c = 1.f, et_yaw_s = 0.f, et_fovinv = 1.f;
static float et_yaw_deg, et_fovk;
static uint32_t et_v0, et_v1, et_p0, et_p1, et_sv1; static int et_armed, et_flag;
static unsigned et_n, et_n_main, et_n_other, et_n_mod; static float et_tx0, et_tx1; static double et_last;
static float et_seen[2][6]; static int et_nseen[2];

static int et_active(void) {
    if (et_state < 0) {
        const char *s = getenv("PWR_VR_EYETEST"), *y = getenv("PWR_VR_YAW"), *f = getenv("PWR_VR_FOVK"), *fl = getenv("PWR_VR_FILTER");
        et_has_shift = (s && *s); et_has_yaw = (y && *y); et_has_fov = (f && *f);
        et_filter_all = (fl && strcmp(fl, "all") == 0);
        if (et_has_shift) et_off = (float)atof(s);
        if (et_has_yaw) { et_yaw_deg = (float)atof(y); double r = (double)et_yaw_deg * 3.14159265358979323846 / 180.0;
                          et_yaw_c = (float)cos(r); et_yaw_s = (float)sin(r); }
        if (et_has_fov) { et_fovk = (float)atof(f); if (et_fovk > 0.f) et_fovinv = 1.f / et_fovk; else et_has_fov = 0; }
        et_state = (et_has_shift || et_has_yaw || et_has_fov) ? 1 : 0;
        if (et_state)
            fprintf(stderr, "vr: eyetest hook ON: shift=%s(%g) yaw=%s(%g deg) fovk=%s(%g) filter=%s\n",
                    et_has_shift ? "on" : "off", (double)et_off, et_has_yaw ? "on" : "off", (double)et_yaw_deg,
                    et_has_fov ? "on" : "off", (double)et_fovk, et_filter_all ? "all" : "main");
    }
    return et_state;
}

static float rdf(uint32_t a) { float f; memcpy(&f, g_mem + a, 4); return f; }
static void wrf(uint32_t a, float f) { memcpy(g_mem + a, &f, 4); }

static void et_note(int idx, float v) {
    for (int i = 0; i < et_nseen[idx]; i++) if (et_seen[idx][i] == v) return;
    if (et_nseen[idx] < 6) et_seen[idx][et_nseen[idx]++] = v;
}

static void et_yaw_view(uint32_t v) {
    for (int j = 0; j < 4; j++) {
        float r0 = rdf(v + 4 * j), r2 = rdf(v + 32 + 4 * j);
        wrf(v + 4 * j, et_yaw_c * r0 - et_yaw_s * r2);
        wrf(v + 32 + 4 * j, et_yaw_s * r0 + et_yaw_c * r2);
    }
}

static void et_fov_proj(uint32_t p) {
    for (int i = 0; i < 8; i++) wrf(p + 4 * i, rdf(p + 4 * i) * et_fovinv);
}

void vr_eyetest_pre(CPU *c) {   /* VR F3 eyetest */
    et_armed = 0;
    if (!et_active()) return;
    if (c->r[14] != EYETEST_CALLER_LR) return;
    et_p0 = c->r[1]; et_v0 = c->r[2]; et_p1 = c->r[3]; et_v1 = rd32(c->r[13]);
    et_flag = g_mem[ET_FLAG_ADDR];
    et_armed = 1;
}

void vr_eyetest_post(CPU *c) {   /* VR F3 eyetest */
    (void)c;
    if (!et_state || !et_armed) return;
    et_armed = 0;
    et_n++;
    if (et_flag == 1) et_n_main++; else et_n_other++;
    et_note(0, rdf(et_p0)); et_note(1, rdf(et_p0 + 20));
    if (et_filter_all || et_flag == 1) {
        if (et_has_shift) wrf(et_v0 + 12, rdf(et_v0 + 12) + et_off);
        if (et_has_yaw) { et_yaw_view(et_v0); et_yaw_view(et_v1); }
        if (et_has_fov) { et_fov_proj(et_p0); et_fov_proj(et_p1); }
        et_n_mod++;
    }
    et_tx0 = rdf(et_v0 + 12); et_tx1 = rdf(et_v1 + 12);
    struct timespec ts; clock_gettime(CLOCK_MONOTONIC, &ts);
    double now = (double)ts.tv_sec + ts.tv_nsec * 1e-9;
    if (now - et_last >= 1.0) {
        et_last = now;
        uint32_t q0 = rd32(0x30d12c), q1 = rd32(0x30d130), t0 = 0, t1 = 0;
        if (q0) t0 = rd32(q0 + 0x18);
        if (q1) t1 = rd32(q1 + 0x18);
        char a[128], b[128]; a[0] = b[0] = 0;
        for (int i = 0; i < et_nseen[0]; i++) snprintf(a + strlen(a), sizeof a - strlen(a), "%s%g", i ? "," : "", (double)et_seen[0][i]);
        for (int i = 0; i < et_nseen[1]; i++) snprintf(b + strlen(b), sizeof b - strlen(b), "%s%g", i ? "," : "", (double)et_seen[1][i]);
        fprintf(stderr, "vr: eyetest calls=%u flag1=%u flag0=%u modified=%u proj0[0][0]={%s} proj0[1][1]={%s} view tx0=%g tx1=%g tgt0=0x%x tgt1=0x%x\n",
                et_n, et_n_main, et_n_other, et_n_mod, a, b, (double)et_tx0, (double)et_tx1, t0, t1);
    }
}
