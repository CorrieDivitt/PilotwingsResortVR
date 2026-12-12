/* VR F3 head: upstream camera test, off unless a switch is set (environment variables):
 *   PWR_VR_HEAD_YAW=<deg>  after f_0020a864 (copies the 48-byte camera, 3x4 float32 rows right +0x00, up +0x0c, forward +0x18,
 *                          position +0x24, into 0x303d38 (cull) and 0x30ce5c (render)), rotate both copies about the camera's own
 *                          UP axis (positive = turn left). Position and up are left alone; the source camera is never written.
 *   PWR_VR_HEAD_FOVK=<k>   before f_0020a894(s0 near, s1 far, s2 fov radians): s2 = 2*atan(k*tan(s2/2)).
 * Both only act on the world call (r14 == the BL address in f_00115920). Once per second a log line gives the calls grouped by r14.
 * Turn left by t: fwd' = c*fwd - s*right, right' = c*right + s*fwd (left = -right; keeps the rows orthonormal). */
#include "cpu.h"
#include "runtime.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

/* VR F3 head */
#define HD_CAM_LR 0x001159a0u
#define HD_PROJ_LR 0x001159c8u
#define HD_CULL 0x00303d38u
#define HD_REND 0x0030ce5cu
static int hd_state = -1;   /* -1 unread, 0 off, 1 on */
static int hd_has_yaw, hd_has_fov;
static float hd_yaw_deg, hd_c = 1.f, hd_s = 0.f, hd_k = 1.f;
static uint32_t hd_lr_cam;   /* r14 seen at entry of f_0020a864 (the post hook runs after the body) */
static struct { uint32_t lr[6]; unsigned n[6]; int cnt; unsigned other; } hd_g[2];   /* 0 = camera, 1 = projection */
static unsigned hd_mod_cam, hd_mod_proj;
static float hd_fov_in, hd_fov_out; static int hd_fov_seen;
static double hd_last;

static float hd_rdf(uint32_t a) { float f; memcpy(&f, g_mem + a, 4); return f; }
static void hd_wrf(uint32_t a, float f) { memcpy(g_mem + a, &f, 4); }

static int hd_active(void) {
    if (hd_state < 0) {
        const char *y = getenv("PWR_VR_HEAD_YAW"), *f = getenv("PWR_VR_HEAD_FOVK");
        hd_has_yaw = (y && *y); hd_has_fov = (f && *f);
        if (hd_has_yaw) { hd_yaw_deg = (float)atof(y); double r = (double)hd_yaw_deg * 3.14159265358979323846 / 180.0;
                          hd_c = (float)cos(r); hd_s = (float)sin(r); }
        if (hd_has_fov) { hd_k = (float)atof(f); if (!(hd_k > 0.f)) hd_has_fov = 0; }
        hd_state = (hd_has_yaw || hd_has_fov) ? 1 : 0;
        if (hd_state)
            fprintf(stderr, "vr: head hook ON: yaw=%s(%g deg) fovk=%s(%g) camera-BL=0x%x projection-BL=0x%x\n",
                    hd_has_yaw ? "on" : "off", (double)hd_yaw_deg, hd_has_fov ? "on" : "off", (double)hd_k, HD_CAM_LR, HD_PROJ_LR);
    }
    return hd_state;
}

static void hd_count(int g, uint32_t lr) {
    for (int i = 0; i < hd_g[g].cnt; i++) if (hd_g[g].lr[i] == lr) { hd_g[g].n[i]++; return; }
    if (hd_g[g].cnt < 6) { hd_g[g].lr[hd_g[g].cnt] = lr; hd_g[g].n[hd_g[g].cnt++] = 1; }
    else hd_g[g].other++;
}

static void hd_report(void) {
    struct timespec ts; clock_gettime(CLOCK_MONOTONIC, &ts);
    double now = (double)ts.tv_sec + ts.tv_nsec * 1e-9;
    if (now - hd_last < 1.0) return;
    hd_last = now;
    char b[2][200];
    for (int g = 0; g < 2; g++) {
        b[g][0] = 0;
        for (int i = 0; i < hd_g[g].cnt; i++)
            snprintf(b[g] + strlen(b[g]), sizeof b[g] - strlen(b[g]), "%s0x%x:%u", i ? "," : "", hd_g[g].lr[i], hd_g[g].n[i]);
        if (hd_g[g].other) snprintf(b[g] + strlen(b[g]), sizeof b[g] - strlen(b[g]), ",other:%u", hd_g[g].other);
        hd_g[g].cnt = 0; hd_g[g].other = 0;
    }
    fprintf(stderr, "vr: head cam[a864]={%s} proj[a894]={%s} modified cam=%u proj=%u last fov in=%g out=%g deg [0x2f185c]=0x%x\n",
            b[0], b[1], hd_mod_cam, hd_mod_proj, hd_fov_seen ? (double)hd_fov_in : 0.0, hd_fov_seen ? (double)hd_fov_out : 0.0,
            rd32(0x2f185c));
    hd_mod_cam = hd_mod_proj = 0;
}

void vr_head_cam_pre(CPU *c) {   /* VR F3 head: entry of f_0020a864 */
    hd_lr_cam = c->r[14];
    if (!hd_active()) return;
    hd_count(0, c->r[14]);
}

static void hd_yaw_copy(uint32_t m) {
    float r[3], f[3];
    for (int j = 0; j < 3; j++) { r[j] = hd_rdf(m + 4 * j); f[j] = hd_rdf(m + 0x18 + 4 * j); }
    for (int j = 0; j < 3; j++) {
        hd_wrf(m + 4 * j, hd_c * r[j] + hd_s * f[j]);
        hd_wrf(m + 0x18 + 4 * j, hd_c * f[j] - hd_s * r[j]);
    }
}

void vr_head_cam_post(CPU *c) {   /* VR F3 head: after f_0020a864 */
    (void)c;
    if (!hd_state) return;
    if (hd_has_yaw && hd_lr_cam == HD_CAM_LR) { hd_yaw_copy(HD_CULL); hd_yaw_copy(HD_REND); hd_mod_cam++; }
    hd_report();
}

void vr_head_proj_pre(CPU *c) {   /* VR F3 head: entry of f_0020a894 */
    if (!hd_active()) return;
    hd_count(1, c->r[14]);
    if (hd_has_fov && c->r[14] == HD_PROJ_LR) {
        float in = fS(c, 2);
        float out = (float)(2.0 * atan((double)hd_k * tan((double)in * 0.5)));
        sS(c, 2, out);
        hd_fov_in = in * (float)(180.0 / 3.14159265358979323846); hd_fov_out = out * (float)(180.0 / 3.14159265358979323846);
        hd_fov_seen = 1; hd_mod_proj++;
    }
}
