/* VR F3-host steps 1-3: an OpenXR host that runs beside the flat game. Steps 1+2: empty frames. Step 3: the game thread copies the
 * top-screen eye images into two swapchains and the XR thread shows them on quad layers (see the step 3 section below).
 * Switch: environment PWR_VR=1. Unset (or anything else): nothing in this file runs (no DLL load, no thread, no Vulkan extension).
 *
 * Loader: no link dependency. If openxr_loader.dll sits beside pwr.exe it is used; otherwise the active runtime is read from
 * HKLM\SOFTWARE\Khronos\OpenXR\1 (ActiveRuntime, or env XR_RUNTIME_JSON), its library_path is loaded and
 * xrNegotiateLoaderRuntimeInterface gives the getInstanceProcAddr.
 * Step 1 (vr_xr_init): instance with XR_KHR_vulkan_enable2, system, Vulkan requirements, stereo views, blend modes.
 * Step 2: the Vulkan instance and device are created THROUGH the runtime (video.c calls the vr_xr_create_vk_* wrappers), then
 * the session + reference space, and a thread that polls events and runs xrWaitFrame/xrBeginFrame/xrEndFrame (layerCount 0).
 * The game's 60 Hz loop (main.c) is never paced by this thread. Every XR call that may touch the Vulkan queue (session
 * begin/end, xrBeginFrame, xrEndFrame) runs under video_queue_lock (the queue is shared with the game's renderer).
 * Log lines go to stderr (pwr.log), prefixed "vr:". */
#include "vr_xr.h"
#define XR_NO_PROTOTYPES
#define XR_USE_GRAPHICS_API_VULKAN
#include "third_party/openxr/openxr.h"
#include "third_party/openxr/openxr_platform.h"
#include "third_party/openxr/openxr_loader_negotiation.h"
#include <pthread.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <string.h>
#include <time.h>
#ifdef _WIN32
#include <windows.h>
#else
#include <dlfcn.h>
#endif

extern void video_queue_lock(void);
extern void video_queue_unlock(void);
extern unsigned g_gsp_top_swaps, g_vid_presented;

#define PFN_LIST(X) \
    X(xrEnumerateInstanceExtensionProperties) X(xrCreateInstance) X(xrDestroyInstance) X(xrGetInstanceProperties) \
    X(xrResultToString) X(xrGetSystem) X(xrGetSystemProperties) X(xrEnumerateViewConfigurationViews) \
    X(xrEnumerateEnvironmentBlendModes) X(xrCreateSession) X(xrDestroySession) X(xrCreateReferenceSpace) X(xrDestroySpace) \
    X(xrPollEvent) X(xrBeginSession) X(xrEndSession) X(xrRequestExitSession) X(xrWaitFrame) X(xrBeginFrame) X(xrEndFrame) \
    X(xrLocateSpace) X(xrEnumerateSwapchainFormats) X(xrCreateSwapchain) X(xrDestroySwapchain) X(xrEnumerateSwapchainImages) \
    X(xrAcquireSwapchainImage) X(xrWaitSwapchainImage) X(xrReleaseSwapchainImage) \
    X(xrGetVulkanGraphicsRequirements2KHR) X(xrCreateVulkanInstanceKHR) X(xrGetVulkanGraphicsDevice2KHR) X(xrCreateVulkanDeviceKHR)
#define X(n) static PFN_##n n;
PFN_LIST(X)
#undef X
static PFN_xrGetInstanceProcAddr xr_gipa;

static XrInstance g_inst;
static XrSystemId g_sys;
static XrSession g_sess;
static XrSpace g_space, g_head_space;   /* LOCAL (or STAGE) space; VIEW space for the initial head pose */
static XrEnvironmentBlendMode g_blend = XR_ENVIRONMENT_BLEND_MODE_OPAQUE;
static XrGraphicsRequirementsVulkan2KHR g_req;
static int g_loaded, g_active;   /* g_active: set once init succeeded, cleared on abort */
static pthread_t g_thr;
static volatile int g_thr_started, g_stop, g_running;   /* g_running: xrBeginSession done, not yet stopping */

static int g_own;   /* PWR_VR_QUEUE=own took effect: the session is on queue index 1, nothing of ours touches that queue */
static int g_gv;    /* game thread only: it holds video_queue_lock (acquire, big case) */
static int g_xh;    /* it holds xr_queue_lock (set by xq_lock_timed, cleared by xqh_unlock; PWR_VR_SWLOCK=0 lets the game thread run without it) */
static pthread_mutex_t xq_mx = PTHREAD_MUTEX_INITIALIZER;   /* xr_queue_lock: every XR call that may submit on the runtime's queue (own mode only) */
static void xq_lock(void) { if (g_own) pthread_mutex_lock(&xq_mx); }
static void xq_unlock(void) { if (g_own) pthread_mutex_unlock(&xq_mx); }
/* the lock for an XR call that may use the runtime's queue: own mode xr_queue_lock, shared mode video_queue_lock (as before) */
static void ra_lock(void) { if (g_own) pthread_mutex_lock(&xq_mx); else video_queue_lock(); }
static void ra_unlock(void) { if (g_own) pthread_mutex_unlock(&xq_mx); else video_queue_unlock(); }

static void vlog(const char *fmt, ...) {
    char b[768]; va_list ap; va_start(ap, fmt); vsnprintf(b, sizeof b, fmt, ap); va_end(ap);
    fprintf(stderr, "vr: %s\n", b);
}
static const char *rs(XrResult r) {
    static __thread char buf[XR_MAX_RESULT_STRING_SIZE + 16];
    char s[XR_MAX_RESULT_STRING_SIZE]; s[0] = 0;
    if (xrResultToString && g_inst && xrResultToString(g_inst, r, s) == XR_SUCCESS && s[0]) snprintf(buf, sizeof buf, "%s (%d)", s, (int)r);
    else snprintf(buf, sizeof buf, "XrResult %d", (int)r);
    return buf;
}
static double now_s(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + t.tv_nsec * 1e-9; }

int vr_xr_enabled(void) { const char *e = getenv("PWR_VR"); return e && !strcmp(e, "1"); }

/* ---------------- loading the runtime ---------------- */
#ifdef _WIN32
typedef HMODULE lib_t;
static lib_t lib_open(const char *p) { return LoadLibraryExA(p, NULL, LOAD_WITH_ALTERED_SEARCH_PATH); }
static void *lib_sym(lib_t l, const char *n) { return (void *)GetProcAddress(l, n); }
#else
typedef void *lib_t;
static lib_t lib_open(const char *p) { return dlopen(p, RTLD_NOW | RTLD_LOCAL); }
static void *lib_sym(lib_t l, const char *n) { return dlsym(l, n); }
#endif

/* "library_path" value of a runtime manifest (unescapes \\ \/ \"); returns 0 on success */
static int json_library_path(const char *json, char *out, size_t cap) {
    const char *p = strstr(json, "\"library_path\"");
    if (!p) return -1;
    p = strchr(p + 14, ':'); if (!p) return -1;
    p = strchr(p, '"'); if (!p) return -1;
    p++;
    size_t n = 0;
    while (*p && *p != '"' && n + 1 < cap) {
        if (*p == '\\' && p[1]) p++;
        out[n++] = *p++;
    }
    out[n] = 0;
    return n ? 0 : -1;
}

static int load_runtime(void) {
    char dllpath[1024] = "", exedir[1024] = "";
#ifdef _WIN32
    DWORD n = GetModuleFileNameA(NULL, exedir, sizeof exedir);
    if (n > 0 && n < sizeof exedir) { char *s = strrchr(exedir, '\\'); if (s) *s = 0; } else exedir[0] = 0;
    if (exedir[0]) {
        snprintf(dllpath, sizeof dllpath, "%s\\openxr_loader.dll", exedir);
        DWORD at = GetFileAttributesA(dllpath);
        if (at != INVALID_FILE_ATTRIBUTES) {
            lib_t l = lib_open(dllpath);
            xr_gipa = l ? (PFN_xrGetInstanceProcAddr)lib_sym(l, "xrGetInstanceProcAddr") : NULL;
            if (xr_gipa) { vlog("loader: using openxr_loader.dll beside pwr.exe: %s", dllpath); return 0; }
            vlog("loader: %s exists but did not load or has no xrGetInstanceProcAddr (error %lu); trying the active runtime", dllpath, (unsigned long)GetLastError());
        }
    }
#endif
    char json[1024] = "";
    const char *env = getenv("XR_RUNTIME_JSON");
    if (env && *env) { snprintf(json, sizeof json, "%s", env); vlog("loader: runtime manifest from XR_RUNTIME_JSON: %s", json); }
#ifdef _WIN32
    else {
        HKEY k; DWORD sz = sizeof json - 1, type = 0;
        LONG e = RegOpenKeyExA(HKEY_LOCAL_MACHINE, "SOFTWARE\\Khronos\\OpenXR\\1", 0, KEY_READ | KEY_WOW64_64KEY, &k);
        if (e == ERROR_SUCCESS) {
            e = RegQueryValueExA(k, "ActiveRuntime", NULL, &type, (BYTE *)json, &sz);
            RegCloseKey(k);
            if (e == ERROR_SUCCESS && type == REG_SZ) json[sz < sizeof json ? sz : sizeof json - 1] = 0; else json[0] = 0;
        }
        if (!json[0]) { vlog("loader: FAILED: no ActiveRuntime in HKLM\\SOFTWARE\\Khronos\\OpenXR\\1 (registry error %ld)", (long)e); return -1; }
        vlog("loader: ActiveRuntime manifest: %s", json);
    }
#else
    else { vlog("loader: FAILED: set XR_RUNTIME_JSON (no registry on this platform)"); return -1; }
#endif
    FILE *f = fopen(json, "rb");
    if (!f) { vlog("loader: FAILED: cannot open manifest %s", json); return -1; }
    char *buf = calloc(1, 65536); size_t rd = fread(buf, 1, 65535, f); fclose(f); (void)rd;
    char lp[1024];
    int pe = json_library_path(buf, lp, sizeof lp);
    free(buf);
    if (pe) { vlog("loader: FAILED: no runtime.library_path in %s", json); return -1; }
    int absolute = lp[0] == '/' || lp[0] == '\\' || (lp[0] && lp[1] == ':');
    if (absolute) snprintf(dllpath, sizeof dllpath, "%s", lp);
    else {
        char dir[1024]; snprintf(dir, sizeof dir, "%s", json);
        char *s = strrchr(dir, '\\'), *s2 = strrchr(dir, '/'); if (s2 > s) s = s2;
        if (s) *s = 0; else strcpy(dir, ".");
        snprintf(dllpath, sizeof dllpath, "%s\\%s", dir, lp);
    }
    lib_t l = lib_open(dllpath);
    if (!l) {
#ifdef _WIN32
        vlog("loader: FAILED: LoadLibrary(%s) error %lu", dllpath, (unsigned long)GetLastError());
#else
        vlog("loader: FAILED: dlopen(%s)", dllpath);
#endif
        return -1;
    }
    PFN_xrNegotiateLoaderRuntimeInterface neg = (PFN_xrNegotiateLoaderRuntimeInterface)lib_sym(l, "xrNegotiateLoaderRuntimeInterface");
    if (!neg) { vlog("loader: FAILED: %s has no xrNegotiateLoaderRuntimeInterface", dllpath); return -1; }
    XrNegotiateLoaderInfo li; memset(&li, 0, sizeof li);
    li.structType = XR_LOADER_INTERFACE_STRUCT_LOADER_INFO; li.structVersion = XR_LOADER_INFO_STRUCT_VERSION; li.structSize = sizeof li;
    li.minInterfaceVersion = 1; li.maxInterfaceVersion = XR_CURRENT_LOADER_RUNTIME_VERSION;
    li.minApiVersion = XR_MAKE_VERSION(1, 0, 0); li.maxApiVersion = XR_MAKE_VERSION(1, 0x3ff, 0xfff);
    XrNegotiateRuntimeRequest rq; memset(&rq, 0, sizeof rq);
    rq.structType = XR_LOADER_INTERFACE_STRUCT_RUNTIME_REQUEST; rq.structVersion = XR_RUNTIME_INFO_STRUCT_VERSION; rq.structSize = sizeof rq;
    XrResult r = neg(&li, &rq);
    if (r != XR_SUCCESS || !rq.getInstanceProcAddr) { vlog("loader: FAILED: xrNegotiateLoaderRuntimeInterface in %s returned %d", dllpath, (int)r); return -1; }
    xr_gipa = rq.getInstanceProcAddr;
    vlog("loader: negotiated with the runtime DLL %s (interface version %u, API %u.%u.%u)", dllpath, rq.runtimeInterfaceVersion,
         XR_VERSION_MAJOR(rq.runtimeApiVersion), XR_VERSION_MINOR(rq.runtimeApiVersion), XR_VERSION_PATCH(rq.runtimeApiVersion));
    return 0;
}

static int load_global_procs(void) {   /* before the instance exists */
    if (xr_gipa(XR_NULL_HANDLE, "xrEnumerateInstanceExtensionProperties", (PFN_xrVoidFunction *)&xrEnumerateInstanceExtensionProperties) != XR_SUCCESS ||
        xr_gipa(XR_NULL_HANDLE, "xrCreateInstance", (PFN_xrVoidFunction *)&xrCreateInstance) != XR_SUCCESS) {
        vlog("init: FAILED: runtime has no xrCreateInstance / xrEnumerateInstanceExtensionProperties"); return -1;
    }
    return 0;
}
static int load_instance_procs(void) {
    int bad = 0;
#define X(n) if (strcmp(#n, "xrEnumerateInstanceExtensionProperties") && strcmp(#n, "xrCreateInstance") && \
                 xr_gipa(g_inst, #n, (PFN_xrVoidFunction *)&n) != XR_SUCCESS) { vlog("init: FAILED: runtime has no %s", #n); bad = 1; }
    PFN_LIST(X)
#undef X
    return bad ? -1 : 0;
}

/* ---------------- step 1 ---------------- */
void vr_xr_abort(void) {
    if (g_inst && xrDestroyInstance) xrDestroyInstance(g_inst);
    g_inst = XR_NULL_HANDLE; g_active = 0;
    vlog("abort: OpenXR host given up, the game continues flat");
}

int vr_xr_init(void) {
    if (!vr_xr_enabled()) return -1;
    vlog("PWR_VR=1: starting the OpenXR host (step 1-3: session, eye images on quad layers); PWR_VR_IGNORE_VKMAX=%s", getenv("PWR_VR_IGNORE_VKMAX") && !strcmp(getenv("PWR_VR_IGNORE_VKMAX"), "1") ? "1 (on)" : "off");
    if (!g_loaded) { if (load_runtime() || load_global_procs()) return -1; g_loaded = 1; }
    uint32_t ne = 0; int have = 0;
    XrResult r = xrEnumerateInstanceExtensionProperties(NULL, 0, &ne, NULL);
    if (r == XR_SUCCESS && ne) {
        XrExtensionProperties *ep = calloc(ne, sizeof *ep);
        for (uint32_t i = 0; i < ne; i++) ep[i].type = XR_TYPE_EXTENSION_PROPERTIES;
        if (xrEnumerateInstanceExtensionProperties(NULL, ne, &ne, ep) == XR_SUCCESS)
            for (uint32_t i = 0; i < ne; i++) if (!strcmp(ep[i].extensionName, XR_KHR_VULKAN_ENABLE2_EXTENSION_NAME)) have = 1;
        free(ep);
    }
    vlog("step1: runtime lists %u instance extensions; %s %s", ne, XR_KHR_VULKAN_ENABLE2_EXTENSION_NAME, have ? "present" : "MISSING");
    if (!have) return -1;
    const char *exts[] = { XR_KHR_VULKAN_ENABLE2_EXTENSION_NAME };
    XrInstanceCreateInfo ci; memset(&ci, 0, sizeof ci);
    ci.type = XR_TYPE_INSTANCE_CREATE_INFO;
    snprintf(ci.applicationInfo.applicationName, sizeof ci.applicationInfo.applicationName, "pwr");
    ci.applicationInfo.applicationVersion = 1;
    snprintf(ci.applicationInfo.engineName, sizeof ci.applicationInfo.engineName, "pwr-vr");
    ci.applicationInfo.apiVersion = XR_API_VERSION_1_0;
    ci.enabledExtensionCount = 1; ci.enabledExtensionNames = exts;
    r = xrCreateInstance(&ci, &g_inst);
    if (r != XR_SUCCESS) { vlog("step1: FAILED xrCreateInstance: %s", rs(r)); g_inst = XR_NULL_HANDLE; return -1; }
    if (load_instance_procs()) { vr_xr_abort(); return -1; }
    XrInstanceProperties ip = { XR_TYPE_INSTANCE_PROPERTIES };
    r = xrGetInstanceProperties(g_inst, &ip);
    vlog("step1: xrCreateInstance OK; runtime \"%s\" %u.%u.%u (xrGetInstanceProperties: %s)", ip.runtimeName,
         XR_VERSION_MAJOR(ip.runtimeVersion), XR_VERSION_MINOR(ip.runtimeVersion), XR_VERSION_PATCH(ip.runtimeVersion), rs(r));
    XrSystemGetInfo si = { XR_TYPE_SYSTEM_GET_INFO }; si.formFactor = XR_FORM_FACTOR_HEAD_MOUNTED_DISPLAY;
    r = xrGetSystem(g_inst, &si, &g_sys);
    if (r != XR_SUCCESS) { vlog("step1: FAILED xrGetSystem (HMD): %s", rs(r)); vr_xr_abort(); return -1; }
    XrSystemProperties sp = { XR_TYPE_SYSTEM_PROPERTIES };
    r = xrGetSystemProperties(g_inst, g_sys, &sp);
    vlog("step1: xrGetSystem OK; system \"%s\" (xrGetSystemProperties: %s)", r == XR_SUCCESS ? sp.systemName : "?", rs(r));
    g_req.type = XR_TYPE_GRAPHICS_REQUIREMENTS_VULKAN2_KHR;
    r = xrGetVulkanGraphicsRequirements2KHR(g_inst, g_sys, &g_req);
    if (r != XR_SUCCESS) { vlog("step1: FAILED xrGetVulkanGraphicsRequirements2KHR: %s", rs(r)); vr_xr_abort(); return -1; }
    vlog("step1: runtime accepts Vulkan %u.%u.%u to %u.%u.%u", XR_VERSION_MAJOR(g_req.minApiVersionSupported), XR_VERSION_MINOR(g_req.minApiVersionSupported),
         XR_VERSION_PATCH(g_req.minApiVersionSupported), XR_VERSION_MAJOR(g_req.maxApiVersionSupported), XR_VERSION_MINOR(g_req.maxApiVersionSupported),
         XR_VERSION_PATCH(g_req.maxApiVersionSupported));
    uint32_t nv = 0;
    r = xrEnumerateViewConfigurationViews(g_inst, g_sys, XR_VIEW_CONFIGURATION_TYPE_PRIMARY_STEREO, 0, &nv, NULL);
    if (r == XR_SUCCESS && nv) {
        XrViewConfigurationView *v = calloc(nv, sizeof *v);
        for (uint32_t i = 0; i < nv; i++) v[i].type = XR_TYPE_VIEW_CONFIGURATION_VIEW;
        r = xrEnumerateViewConfigurationViews(g_inst, g_sys, XR_VIEW_CONFIGURATION_TYPE_PRIMARY_STEREO, nv, &nv, v);
        if (r == XR_SUCCESS)
            for (uint32_t i = 0; i < nv; i++)
                vlog("step1: stereo view %u: recommended %ux%u, max %ux%u, recommended samples %u, max swapchain samples %u", i, v[i].recommendedImageRectWidth,
                     v[i].recommendedImageRectHeight, v[i].maxImageRectWidth, v[i].maxImageRectHeight, v[i].recommendedSwapchainSampleCount, v[i].maxSwapchainSampleCount);
        free(v);
    }
    if (r != XR_SUCCESS || !nv) vlog("step1: xrEnumerateViewConfigurationViews(stereo): %s, %u views", rs(r), nv);
    uint32_t nb = 0; XrEnvironmentBlendMode bm[8];
    r = xrEnumerateEnvironmentBlendModes(g_inst, g_sys, XR_VIEW_CONFIGURATION_TYPE_PRIMARY_STEREO, 8, &nb, bm);
    if (r == XR_SUCCESS && nb) {
        int op = 0; char s[128] = ""; size_t o = 0;
        for (uint32_t i = 0; i < nb && o < 100; i++) { o += (size_t)snprintf(s + o, sizeof s - o, "%s%d", i ? "," : "", (int)bm[i]); if (bm[i] == XR_ENVIRONMENT_BLEND_MODE_OPAQUE) op = 1; }
        g_blend = op ? XR_ENVIRONMENT_BLEND_MODE_OPAQUE : bm[0];
        vlog("step1: blend modes [%s] (1=opaque 2=additive 3=alpha); using %d", s, (int)g_blend);
    } else vlog("step1: xrEnumerateEnvironmentBlendModes: %s (%u modes); using opaque", rs(r), nb);
    g_active = 1;
    vlog("step1: done");
    return 0;
}

/* ---------------- step 2: Vulkan through the runtime ---------------- */
VkResult vr_xr_create_vk_instance(const VkInstanceCreateInfo *ci, VkInstance *out) {
    if (!g_active) return VK_ERROR_INITIALIZATION_FAILED;
    uint32_t ours = ci->pApplicationInfo ? ci->pApplicationInfo->apiVersion : VK_API_VERSION_1_0;
    int ok = XR_VERSION_MAJOR(ours) * 1000000ull + XR_VERSION_MINOR(ours) * 1000ull >= XR_VERSION_MAJOR(g_req.minApiVersionSupported) * 1000000ull + XR_VERSION_MINOR(g_req.minApiVersionSupported) * 1000ull &&
             XR_VERSION_MAJOR(ours) * 1000000ull + XR_VERSION_MINOR(ours) * 1000ull <= XR_VERSION_MAJOR(g_req.maxApiVersionSupported) * 1000000ull + XR_VERSION_MINOR(g_req.maxApiVersionSupported) * 1000ull;
    vlog("step2: our Vulkan apiVersion %u.%u.%u vs runtime range %u.%u to %u.%u: %s", VK_VERSION_MAJOR(ours), VK_VERSION_MINOR(ours), VK_VERSION_PATCH(ours),
         XR_VERSION_MAJOR(g_req.minApiVersionSupported), XR_VERSION_MINOR(g_req.minApiVersionSupported), XR_VERSION_MAJOR(g_req.maxApiVersionSupported),
         XR_VERSION_MINOR(g_req.maxApiVersionSupported), ok ? "inside" : "OUTSIDE (falling back to flat)");
    if (!ok) {
        uint64_t o = VK_VERSION_MAJOR(ours) * 1000000ull + VK_VERSION_MINOR(ours) * 1000ull;
        uint64_t mx = XR_VERSION_MAJOR(g_req.maxApiVersionSupported) * 1000000ull + XR_VERSION_MINOR(g_req.maxApiVersionSupported) * 1000ull;
        const char *e = getenv("PWR_VR_IGNORE_VKMAX");
        if (e && !strcmp(e, "1") && o > mx) {   /* only the upper bound is waived; below min still falls back */
            vlog("step2: our Vulkan apiVersion %u.%u.%u is above the runtime's max %u.%u; PWR_VR_IGNORE_VKMAX=1: trying anyway", VK_VERSION_MAJOR(ours),
                 VK_VERSION_MINOR(ours), VK_VERSION_PATCH(ours), XR_VERSION_MAJOR(g_req.maxApiVersionSupported), XR_VERSION_MINOR(g_req.maxApiVersionSupported));
        } else return VK_ERROR_INCOMPATIBLE_DRIVER;
    }
    XrVulkanInstanceCreateInfoKHR xi; memset(&xi, 0, sizeof xi);
    xi.type = XR_TYPE_VULKAN_INSTANCE_CREATE_INFO_KHR; xi.systemId = g_sys; xi.pfnGetInstanceProcAddr = vkGetInstanceProcAddr; xi.vulkanCreateInfo = ci;
    VkResult vr = VK_SUCCESS;
    XrResult r = xrCreateVulkanInstanceKHR(g_inst, &xi, out, &vr);
    vlog("step2: xrCreateVulkanInstanceKHR: %s, VkResult %d", rs(r), (int)vr);
    if (r != XR_SUCCESS) return vr != VK_SUCCESS ? vr : VK_ERROR_INITIALIZATION_FAILED;
    return vr;
}

VkPhysicalDevice vr_xr_graphics_device(VkInstance inst) {
    if (!g_active) return NULL;
    XrVulkanGraphicsDeviceGetInfoKHR gi; memset(&gi, 0, sizeof gi);
    gi.type = XR_TYPE_VULKAN_GRAPHICS_DEVICE_GET_INFO_KHR; gi.systemId = g_sys; gi.vulkanInstance = inst;
    VkPhysicalDevice pd = NULL;
    XrResult r = xrGetVulkanGraphicsDevice2KHR(g_inst, &gi, &pd);
    if (r != XR_SUCCESS || !pd) { vlog("step2: FAILED xrGetVulkanGraphicsDevice2KHR: %s (no VkResult from this call; device %p)", rs(r), (void *)pd); return NULL; }
    VkPhysicalDeviceProperties pp; vkGetPhysicalDeviceProperties(pd, &pp);
    vlog("step2: xrGetVulkanGraphicsDevice2KHR: %s, physical device \"%s\" (Vulkan %u.%u.%u)", rs(r), pp.deviceName,
         VK_VERSION_MAJOR(pp.apiVersion), VK_VERSION_MINOR(pp.apiVersion), VK_VERSION_PATCH(pp.apiVersion));
    return pd;
}

VkResult vr_xr_create_vk_device(VkPhysicalDevice phys, const VkDeviceCreateInfo *ci, VkDevice *out) {
    if (!g_active) return VK_ERROR_INITIALIZATION_FAILED;
    XrVulkanDeviceCreateInfoKHR di; memset(&di, 0, sizeof di);
    di.type = XR_TYPE_VULKAN_DEVICE_CREATE_INFO_KHR; di.systemId = g_sys; di.pfnGetInstanceProcAddr = vkGetInstanceProcAddr;
    di.vulkanPhysicalDevice = phys; di.vulkanCreateInfo = ci;
    VkResult vr = VK_SUCCESS;
    XrResult r = xrCreateVulkanDeviceKHR(g_inst, &di, out, &vr);
    vlog("step2: xrCreateVulkanDeviceKHR: %s, VkResult %d", rs(r), (int)vr);
    if (r != XR_SUCCESS) return vr != VK_SUCCESS ? vr : VK_ERROR_INITIALIZATION_FAILED;
    return vr;
}

/* ---------------- step 3: eye images on quad layers ---------------- */
#define FMT_UNORM 37   /* VK_FORMAT_R8G8B8A8_UNORM */
#define FMT_SRGB 43    /* VK_FORMAT_R8G8B8A8_SRGB */
#define FMT_A2B10G10R10 64   /* VK_FORMAT_A2B10G10R10_UNORM_PACK32 */
static struct {
    VkPhysicalDevice phys; int blit[2];   /* blit[e]: swapchain e is filled with vkCmdBlitImage (format differs from the RGBA8 source) */
    int cfg_done, colortest, swapeyes, want_srgb; float quad_w, quad_dist;
    XrSwapchain sc[2]; XrSwapchainImageVulkan2KHR *imgs[2]; uint32_t nimg[2]; int64_t fmt[2]; uint32_t w, h;
    int st[2]; uint32_t idx[2];   /* game thread: 0 not acquired, 1 acquired (wait pending), 2 acquired and waited for */
    int made, dead, released_once[2]; double made_t;   /* under video_queue_lock */
    int pose_ok, pose_fallback; XrPosef pose; double pose_t0; float right[3];   /* XR thread */
    int offered_logged, first_layers_logged;
    pthread_mutex_t mx;   /* the counters below */
    unsigned copies[2], skips[VR_SKIP_N], releases, layer_frames, releases_total, layer_total;
    double lw_sum, lw_max, iw_sum, iw_max; unsigned lw_n, iw_n;
    double xw_sum, xw_max, fw_sum, fw_max; unsigned xw_n, fw_n, fw_to;   /* own queue, game thread: xr_queue_lock wait; release fence wait */
    int lock_span;   /* PWR_VR_LOCK=span: hold video_queue_lock from the layer building through xrEndFrame; default call */
    double tm[4][3];   /* XR thread: sum, max, count of xrWaitFrame, xrBeginFrame, xrEndFrame (the call itself) and the lock held per frame (ms) */
} P = { .mx = PTHREAD_MUTEX_INITIALIZER };

static void pic_cfg(void) {
    if (P.cfg_done) return;
    P.cfg_done = 1;
    const char *e = getenv("PWR_VR_COLORTEST"); P.colortest = e && !strcmp(e, "1");
    e = getenv("PWR_VR_SWAPEYES"); P.swapeyes = e && !strcmp(e, "1");
    e = getenv("PWR_VR_SWAPFMT"); P.want_srgb = !(e && !strcmp(e, "unorm"));
    P.quad_dist = 2.0f; P.quad_w = 1.4f;
    e = getenv("PWR_VR_SWLOCK"); if (e) vlog("vr: PWR_VR_SWLOCK is no longer supported (ignored)");   /* pic_cfg runs once */
    e = getenv("PWR_VR_LOCK"); P.lock_span = e && !strcmp(e, "span");
    e = getenv("PWR_VR_QUAD_DIST"); if (e && atof(e) > 0.2 && atof(e) < 50) P.quad_dist = (float)atof(e);
    e = getenv("PWR_VR_QUAD_W"); if (e && atof(e) > 0.05 && atof(e) < 50) P.quad_w = (float)atof(e);
}
int vr_xr_colortest(void) { pic_cfg(); return P.colortest; }
int vr_xr_pic_enabled(void) { return g_active && g_running && !P.dead; }

static void tm_add(int k, double v) { double *t = P.tm[k]; t[0] += v; if (v > t[1]) t[1] = v; t[2] += 1.0; }   /* XR thread only */
static void stat_add_d(double *sum, double *mx, unsigned *n, double v) {
    pthread_mutex_lock(&P.mx); *sum += v; if (v > *mx) *mx = v; (*n)++; pthread_mutex_unlock(&P.mx);
}
void vr_xr_pic_skip(int reason) {
    if (reason < 0 || reason >= VR_SKIP_N) return;
    pthread_mutex_lock(&P.mx); P.skips[reason]++; pthread_mutex_unlock(&P.mx);
}
void vr_xr_pic_note_source(int eye, uint32_t addr, int slot, uint32_t w, uint32_t h) {   /* game thread */
    static struct { int init; uint32_t addr, w, h; int slot; } last[2]; static int n;
    if (eye < 0 || eye > 1) return;
    if (last[eye].init && last[eye].addr == addr && last[eye].w == w && last[eye].h == h && last[eye].slot == slot) return;
    last[eye].init = 1; last[eye].addr = addr; last[eye].w = w; last[eye].h = h; last[eye].slot = slot;
    if (n++ >= 24) return;
    char hi[48]; if (w) snprintf(hi, sizeof hi, "hi-res %ux%u", w, h); else snprintf(hi, sizeof hi, "hi-res missing");
    vlog("step3: %s eye source addr 0x%08x, scan slot %d, %s%s", eye ? "right" : "left", addr, slot, hi,
         eye && last[0].init && addr == last[0].addr ? " (same address as the left eye)" : "");
}

/* queue lock held */
static void pic_destroy_locked(void) {
    int dance = g_own && !g_gv, had = g_xh;   /* own mode, no video_queue_lock: take it first (lock order video, xr); xr_queue_lock may or may not be held */
    if (dance) { if (had) xq_unlock(); video_queue_lock(); xq_lock(); }
    for (int e = 0; e < 2; e++) {
        if (!P.sc[e]) continue;
        if (P.st[e] == 1) { XrSwapchainImageWaitInfo wi = { XR_TYPE_SWAPCHAIN_IMAGE_WAIT_INFO }; wi.timeout = 100000000; XrResult r = xrWaitSwapchainImage(P.sc[e], &wi); if (r != XR_SUCCESS) vlog("step3: teardown: xrWaitSwapchainImage(%d): %s", e, rs(r)); else P.st[e] = 2; }
        if (P.st[e] >= 1) { XrSwapchainImageReleaseInfo ri = { XR_TYPE_SWAPCHAIN_IMAGE_RELEASE_INFO }; XrResult r = xrReleaseSwapchainImage(P.sc[e], &ri); if (r != XR_SUCCESS) vlog("step3: teardown: xrReleaseSwapchainImage(%d): %s", e, rs(r)); }
        P.st[e] = 0;
        XrResult r = xrDestroySwapchain(P.sc[e]); vlog("step3: xrDestroySwapchain(%d): %s", e, rs(r));
        P.sc[e] = XR_NULL_HANDLE; free(P.imgs[e]); P.imgs[e] = NULL; P.nimg[e] = 0;
    }
    P.made = 0; P.released_once[0] = P.released_once[1] = 0; P.pose_ok = 0;
    if (dance) { if (!had) xq_unlock(); video_queue_unlock(); }
}
static void pic_kill_locked(const char *call, XrResult r) {
    vlog("step3: FAILED %s: %s; the headset picture path is disabled, empty frames only, the flat game continues", call, rs(r));
    P.dead = 1; pic_destroy_locked();
}
static const char *fmt_name(int64_t f) {
    switch (f) { case 37: return "R8G8B8A8_UNORM"; case 43: return "R8G8B8A8_SRGB"; case 44: return "B8G8R8A8_UNORM"; case 50: return "B8G8R8A8_SRGB";
                 case 64: return "A2B10G10R10_UNORM"; case 91: return "R16G16B16A16_UNORM"; case 97: return "R16G16B16A16_SFLOAT"; case 124: return "D16_UNORM";
                 case 126: return "D32_SFLOAT"; case 129: return "D24_UNORM_S8_UINT"; case 130: return "D32_SFLOAT_S8_UINT"; default: return "?"; }
}
/* queue lock held; 0 = ok */
static int pic_create_locked(uint32_t w, uint32_t h) {
    uint32_t nf = 0; XrResult r = xrEnumerateSwapchainFormats(g_sess, 0, &nf, NULL);
    if (r != XR_SUCCESS || !nf) { pic_kill_locked("xrEnumerateSwapchainFormats", r); return -1; }
    int64_t *fm = calloc(nf, sizeof *fm);
    r = xrEnumerateSwapchainFormats(g_sess, nf, &nf, fm);
    if (r != XR_SUCCESS) { free(fm); pic_kill_locked("xrEnumerateSwapchainFormats(2)", r); return -1; }
    int have_unorm = 0, have_srgb = 0;
    if (!P.offered_logged) {
        P.offered_logged = 1; char b[700]; size_t o = 0; b[0] = 0;
        for (uint32_t i = 0; i < nf && o < sizeof b - 48; i++) o += (size_t)snprintf(b + o, sizeof b - o, "%s%lld(%s)", i ? ", " : "", (long long)fm[i], fmt_name(fm[i]));
        vlog("step3: runtime offers %u swapchain formats: %s", nf, b);
    }
    int have_a2 = 0;
    for (uint32_t i = 0; i < nf; i++) { if (fm[i] == FMT_UNORM) have_unorm = 1; if (fm[i] == FMT_SRGB) have_srgb = 1; if (fm[i] == FMT_A2B10G10R10) have_a2 = 1; }
    free(fm);
    /* the "UNORM look": 37 by raw copy if offered, else 64 (A2B10G10R10_UNORM) filled by vkCmdBlitImage from the RGBA8 UNORM source */
    int64_t ufmt = 0; int ublit = 0;
    if (have_unorm) ufmt = FMT_UNORM;
    else if (have_a2) {
        VkFormatProperties fp; memset(&fp, 0, sizeof fp);
        if (P.phys) vkGetPhysicalDeviceFormatProperties(P.phys, (VkFormat)FMT_A2B10G10R10, &fp);
        int ok = (fp.optimalTilingFeatures & VK_FORMAT_FEATURE_BLIT_DST_BIT) != 0;
        vlog("step3: format 64 A2B10G10R10_UNORM optimalTilingFeatures 0x%x, BLIT_DST %s", (unsigned)fp.optimalTilingFeatures, ok ? "yes" : "NO");
        if (ok) { ufmt = FMT_A2B10G10R10; ublit = 1; }
    }
    if (!have_srgb && (P.colortest || P.want_srgb || !ufmt)) {
        vlog("step3: FAILED: the runtime offers no R8G8B8A8_SRGB (43) swapchain format (a raw copy into BGRA would swap channels); the headset picture path is disabled");
        P.dead = 1; return -1;
    }
    P.blit[0] = P.blit[1] = 0;
    if (P.colortest) {
        if (!ufmt) { vlog("step3: COLORTEST: no UNORM-look format usable (37 not offered, 64 missing or no BLIT_DST); both quads fall back to 43 SRGB, the test shows nothing"); ufmt = FMT_SRGB; }
        P.fmt[0] = ufmt; P.blit[0] = ublit; P.fmt[1] = FMT_SRGB;
        vlog("step3: COLORTEST left quad = %lld %s (%s), right quad = %d %s (copy)", (long long)P.fmt[0], fmt_name(P.fmt[0]), ublit ? "blit" : "copy", FMT_SRGB, fmt_name(FMT_SRGB));
    } else if (P.want_srgb) { P.fmt[0] = P.fmt[1] = FMT_SRGB; }
    else if (ufmt) { P.fmt[0] = P.fmt[1] = ufmt; P.blit[0] = P.blit[1] = ublit; }
    else { vlog("step3: PWR_VR_SWAPFMT=unorm: neither 37 nor a blittable 64 is available, falling back to 43 SRGB"); P.fmt[0] = P.fmt[1] = FMT_SRGB; }
    vlog("step3: chosen formats: swapchain 0 = %lld (%s, %s), swapchain 1 = %lld (%s, %s)", (long long)P.fmt[0], fmt_name(P.fmt[0]), P.blit[0] ? "blit" : "copy",
         (long long)P.fmt[1], fmt_name(P.fmt[1]), P.blit[1] ? "blit" : "copy");
    for (int e = 0; e < 2; e++) {
        XrSwapchainCreateInfo ci = { XR_TYPE_SWAPCHAIN_CREATE_INFO };
        ci.usageFlags = XR_SWAPCHAIN_USAGE_COLOR_ATTACHMENT_BIT | XR_SWAPCHAIN_USAGE_TRANSFER_DST_BIT; ci.format = P.fmt[e]; ci.sampleCount = 1;
        ci.width = w; ci.height = h; ci.faceCount = 1; ci.arraySize = 1; ci.mipCount = 1;
        r = xrCreateSwapchain(g_sess, &ci, &P.sc[e]);
        if (r != XR_SUCCESS) { P.sc[e] = XR_NULL_HANDLE; pic_kill_locked(e ? "xrCreateSwapchain(1)" : "xrCreateSwapchain(0)", r); return -1; }
        uint32_t n = 0; r = xrEnumerateSwapchainImages(P.sc[e], 0, &n, NULL);
        if (r != XR_SUCCESS || !n) { pic_kill_locked("xrEnumerateSwapchainImages", r); return -1; }
        P.imgs[e] = calloc(n, sizeof *P.imgs[e]);
        for (uint32_t i = 0; i < n; i++) P.imgs[e][i].type = XR_TYPE_SWAPCHAIN_IMAGE_VULKAN2_KHR;
        r = xrEnumerateSwapchainImages(P.sc[e], n, &n, (XrSwapchainImageBaseHeader *)P.imgs[e]);
        if (r != XR_SUCCESS) { pic_kill_locked("xrEnumerateSwapchainImages(2)", r); return -1; }
        P.nimg[e] = n;
        vlog("step3: swapchain %d: %ux%u (= 400*%u x 240*%u %s), format %lld (%s), %u images", e, w, h, w / 400, h / 240, (w % 400 == 0 && h % 240 == 0 && w / 400 == h / 240) ? "ok" : "UNEXPECTED SIZE",
             (long long)P.fmt[e], fmt_name(P.fmt[e]), n);
    }
    P.w = w; P.h = h; P.made = 1; P.made_t = now_s(); P.st[0] = P.st[1] = 0;
    return 0;
}

static void xq_lock_timed(void) {   /* game thread, own mode */
    if (!g_own) return;
    double t = now_s(); pthread_mutex_lock(&xq_mx); g_xh = 1; stat_add_d(&P.xw_sum, &P.xw_max, &P.xw_n, (now_s() - t) * 1000.0);
}
static void xqh_unlock(void) { g_xh = 0; xq_unlock(); }
int vr_xr_want_own_queue(void) { const char *e = getenv("PWR_VR_QUEUE"); return !(e && !strcmp(e, "shared")); }   /* own is the default */
int vr_xr_own_queue(void) { return g_own; }
void vr_xr_note_fence_wait(double ms, int timed_out) {
    static int logged;
    pthread_mutex_lock(&P.mx); P.fw_sum += ms; if (ms > P.fw_max) P.fw_max = ms; P.fw_n++; if (timed_out) P.fw_to++; pthread_mutex_unlock(&P.mx);
    if (timed_out && logged++ < 10) vlog("step3: release fence wait timed out (%.1f ms); releasing the swapchain images anyway", ms);
}

/* queue lock(s) held by the caller (shared: video_queue_lock; own: xr_queue_lock, plus video_queue_lock when swapchains are made or destroyed) */
static int pic_acquire_body(uint32_t w, uint32_t h, VkImage out[2]) {
    if (P.dead || !g_sess) return -1;
    if (P.made && (P.w != w || P.h != h)) { vlog("step3: eye image size changed %ux%u -> %ux%u: new swapchains", P.w, P.h, w, h); pic_destroy_locked(); }
    if (!P.made && pic_create_locked(w, h)) return -1;
    for (int e = 0; e < 2; e++) {
        if (P.st[e] == 0) {
            XrSwapchainImageAcquireInfo ai = { XR_TYPE_SWAPCHAIN_IMAGE_ACQUIRE_INFO };
            XrResult r = xrAcquireSwapchainImage(P.sc[e], &ai, &P.idx[e]);
            if (r != XR_SUCCESS) { vr_xr_pic_skip(VR_SKIP_ACQUIRE_FAIL); pic_kill_locked(e ? "xrAcquireSwapchainImage(1)" : "xrAcquireSwapchainImage(0)", r); return -1; }
            P.st[e] = 1;
        }
        if (P.st[e] == 1) {
            XrSwapchainImageWaitInfo wi = { XR_TYPE_SWAPCHAIN_IMAGE_WAIT_INFO }; wi.timeout = 100000000;
            double t2 = now_s(); XrResult r = xrWaitSwapchainImage(P.sc[e], &wi);
            stat_add_d(&P.iw_sum, &P.iw_max, &P.iw_n, (now_s() - t2) * 1000.0);
            if (r == XR_TIMEOUT_EXPIRED) { vr_xr_pic_skip(VR_SKIP_WAIT_TIMEOUT); return -1; }   /* stays acquired, waited for again next frame */
            if (r != XR_SUCCESS) { pic_kill_locked(e ? "xrWaitSwapchainImage(1)" : "xrWaitSwapchainImage(0)", r); return -1; }
            P.st[e] = 2;
        }
    }
    for (int e = 0; e < 2; e++) out[e] = P.imgs[e][P.idx[e]].image;
    return 0;
}

int vr_xr_pic_acquire(uint32_t w, uint32_t h, VkImage out[2]) {   /* game thread, scan lock held */
    pic_cfg();
    int big = g_own && (!P.made || P.w != w || P.h != h);   /* swapchains will be (re)made: video_queue_lock too, taken first */
    if (!g_own || big) {
        double t0 = now_s(); video_queue_lock(); g_gv = 1;
        stat_add_d(&P.lw_sum, &P.lw_max, &P.lw_n, (now_s() - t0) * 1000.0);
    }
    int xl = g_own;   /* own mode: acquire/wait always run under xr_queue_lock */
    if (xl) xq_lock_timed();
    int rc = pic_acquire_body(w, h, out);
    if (xl) xqh_unlock();
    if (g_gv) { g_gv = 0; video_queue_unlock(); }
    return rc;
}

int vr_xr_pic_blit(int e) { return e >= 0 && e < 2 && P.blit[e]; }   /* game thread, after vr_xr_pic_acquire */

void vr_xr_pic_release(void) {   /* game thread, after the submit */
    int xl = g_own;
    if (xl) xq_lock_timed();
    else if (!g_own) { double t0 = now_s(); video_queue_lock(); stat_add_d(&P.lw_sum, &P.lw_max, &P.lw_n, (now_s() - t0) * 1000.0); }
    for (int e = 0; e < 2 && P.made; e++) {
        if (P.st[e] != 2) continue;
        XrSwapchainImageReleaseInfo ri = { XR_TYPE_SWAPCHAIN_IMAGE_RELEASE_INFO };
        XrResult r = xrReleaseSwapchainImage(P.sc[e], &ri);
        if (r != XR_SUCCESS) { pic_kill_locked(e ? "xrReleaseSwapchainImage(1)" : "xrReleaseSwapchainImage(0)", r); break; }
        P.st[e] = 0; P.released_once[e] = 1;
        pthread_mutex_lock(&P.mx); P.copies[e]++; P.releases++; P.releases_total++; pthread_mutex_unlock(&P.mx);
    }
    if (xl) xqh_unlock(); else if (!g_own) video_queue_unlock();
}

/* XR thread: the quad pose, once, ahead of the initial head position (yaw only, level) */
static void pic_latch_pose(XrTime t) {
    if (P.pose_ok) return;
    XrPosef pz; memset(&pz, 0, sizeof pz); pz.orientation.w = 1.0f;
    double hx = 0, hy = 0, hz = 0, th = 0; int got = 0;
    if (g_head_space) {
        XrSpaceLocation loc = { XR_TYPE_SPACE_LOCATION };
        XrResult r = xrLocateSpace(g_head_space, g_space, t, &loc);
        if (XR_SUCCEEDED(r) && (loc.locationFlags & XR_SPACE_LOCATION_POSITION_VALID_BIT) && (loc.locationFlags & XR_SPACE_LOCATION_ORIENTATION_VALID_BIT)) {
            double x = loc.pose.orientation.x, y = loc.pose.orientation.y, z = loc.pose.orientation.z, w = loc.pose.orientation.w;
            double fx = -2 * (x * z + w * y), fz = -(1 - 2 * (x * x + y * y)), n = sqrt(fx * fx + fz * fz);
            if (n < 1e-4) { fx = 0; fz = -1; } else { fx /= n; fz /= n; }
            th = atan2(-fx, -fz); hx = loc.pose.position.x + P.quad_dist * fx; hy = loc.pose.position.y; hz = loc.pose.position.z + P.quad_dist * fz; got = 1;
        }
    }
    if (!got) {
        if (P.pose_t0 == 0) P.pose_t0 = now_s();
        if (now_s() - P.pose_t0 < 3.0) return;   /* keep trying for 3 s */
        hz = -P.quad_dist; P.pose_fallback = 1;
    }
    pz.position.x = (float)hx; pz.position.y = (float)hy; pz.position.z = (float)hz;
    pz.orientation.x = 0; pz.orientation.y = (float)sin(th / 2); pz.orientation.z = 0; pz.orientation.w = (float)cos(th / 2);
    P.right[0] = (float)cos(th); P.right[1] = 0; P.right[2] = (float)-sin(th);
    P.pose = pz; P.pose_ok = 1;
    vlog("step3: quad pose %s: position (%.2f, %.2f, %.2f) in LOCAL space, yaw %.1f deg, width %.2f m, height %.2f m, distance %.2f m", got ? "latched ahead of the initial head position" : "FALLBACK (head pose not available)",
         hx, hy, hz, th * 57.29578, P.quad_w, P.quad_w * 240.0f / 400.0f, P.quad_dist);
}
/* queue lock held; fills quads/lp, returns the layer count (0: nothing to show yet) */
static int pic_build_layers(XrCompositionLayerQuad quads[2], const XrCompositionLayerBaseHeader *lp[2]) {
    if (P.dead || !P.made || !P.released_once[0] || !P.released_once[1] || !P.pose_ok) return 0;
    if (now_s() - P.made_t < 1.0) return 0;   /* SteamVR first-layer delay (TTT: 1000 ms after the swapchains were made) */
    float hgt = P.quad_w * 240.0f / 400.0f; int n = 2;
    for (int i = 0; i < 2; i++) {
        XrCompositionLayerQuad *q = &quads[i]; memset(q, 0, sizeof *q);
        q->type = XR_TYPE_COMPOSITION_LAYER_QUAD; q->space = g_space; q->pose = P.pose;
        q->size.width = P.quad_w; q->size.height = hgt;
        q->subImage.imageRect.offset.x = 0; q->subImage.imageRect.offset.y = 0;
        q->subImage.imageRect.extent.width = (int32_t)P.w; q->subImage.imageRect.extent.height = (int32_t)P.h; q->subImage.imageArrayIndex = 0;
        if (P.colortest) {   /* side by side: left quad = swapchain 0 (UNORM), right quad = swapchain 1 (SRGB) */
            float off = (i ? 1.0f : -1.0f) * (P.quad_w * 0.5f + 0.025f);
            q->eyeVisibility = XR_EYE_VISIBILITY_BOTH; q->subImage.swapchain = P.sc[i];
            q->pose.position.x += P.right[0] * off; q->pose.position.z += P.right[2] * off;
        } else {
            q->eyeVisibility = i ? XR_EYE_VISIBILITY_RIGHT : XR_EYE_VISIBILITY_LEFT; q->subImage.swapchain = P.sc[P.swapeyes ? 1 - i : i];
        }
        lp[i] = (const XrCompositionLayerBaseHeader *)q;
    }
    return n;
}

/* ---------------- the XR thread ---------------- */
static const char *state_name(int s) {
    static const char *n[] = { "UNKNOWN", "IDLE", "READY", "SYNCHRONIZED", "VISIBLE", "FOCUSED", "STOPPING", "LOSS_PENDING", "EXITING" };
    return s >= 0 && s <= 8 ? n[s] : "?";
}

static void *xr_thread(void *arg) {
    (void)arg;
    int running = 0, done = 0, exit_asked = 0, fails = 0;
    unsigned xr_frames = 0, xr_total = 0; double period_hz = 0, last_log = now_s(), stop_t = 0;
    unsigned last_game = g_gsp_top_swaps, last_pres = g_vid_presented;
    pic_cfg(); vlog("lock mode: %s (PWR_VR_LOCK=call|span)", P.lock_span ? "span" : "call");
    while (!done) {
        if (g_stop && !exit_asked) {
            exit_asked = 1; stop_t = now_s();
            if (running) { XrResult r = xrRequestExitSession(g_sess); vlog("thread: xrRequestExitSession: %s", rs(r)); }
            else done = 1;
        }
        if (exit_asked && now_s() - stop_t > 2.0) { vlog("thread: session did not stop within 2 s, leaving"); break; }
        XrEventDataBuffer ev;
        for (;;) {
            memset(&ev, 0, sizeof ev); ev.type = XR_TYPE_EVENT_DATA_BUFFER;
            if (xrPollEvent(g_inst, &ev) != XR_SUCCESS) break;
            if (ev.type == XR_TYPE_EVENT_DATA_SESSION_STATE_CHANGED) {
                const XrEventDataSessionStateChanged *c = (const XrEventDataSessionStateChanged *)&ev;
                vlog("session state -> %s (%d)", state_name((int)c->state), (int)c->state);
                if (c->state == XR_SESSION_STATE_READY) {
                    XrSessionBeginInfo bi = { XR_TYPE_SESSION_BEGIN_INFO }; bi.primaryViewConfigurationType = XR_VIEW_CONFIGURATION_TYPE_PRIMARY_STEREO;
                    ra_lock(); XrResult r = xrBeginSession(g_sess, &bi); ra_unlock();
                    vlog("xrBeginSession: %s", rs(r));
                    if (r == XR_SUCCESS) { running = 1; g_running = 1; }
                } else if (c->state == XR_SESSION_STATE_STOPPING) {
                    running = 0; g_running = 0;
                    ra_lock(); XrResult r = xrEndSession(g_sess); ra_unlock();
                    vlog("xrEndSession: %s", rs(r));
                    if (exit_asked) done = 1;
                } else if (c->state == XR_SESSION_STATE_EXITING || c->state == XR_SESSION_STATE_LOSS_PENDING) {
                    vlog("the runtime closed the session; the game continues flat");
                    running = 0; g_running = 0; done = 1;
                }
            } else vlog("event type %d", (int)ev.type);
        }
        if (done) break;
        if (!running) { struct timespec ts = { 0, 5 * 1000000L }; nanosleep(&ts, NULL); continue; }
        XrFrameWaitInfo wi = { XR_TYPE_FRAME_WAIT_INFO }; XrFrameState fs = { XR_TYPE_FRAME_STATE };
        double tw0 = now_s(); XrResult r = xrWaitFrame(g_sess, &wi, &fs); tm_add(0, (now_s() - tw0) * 1000.0);
        if (r == XR_SUCCESS) {
            XrFrameBeginInfo bi = { XR_TYPE_FRAME_BEGIN_INFO };
            ra_lock(); double tb1 = now_s(); r = xrBeginFrame(g_sess, &bi); double tb2 = now_s(); ra_unlock();
            double held = (tb2 - tb1) * 1000.0; tm_add(1, held);
            if (XR_SUCCEEDED(r)) {
                XrFrameEndInfo ei = { XR_TYPE_FRAME_END_INFO }; ei.displayTime = fs.predictedDisplayTime; ei.environmentBlendMode = g_blend; ei.layerCount = 0; ei.layers = NULL;
                XrCompositionLayerQuad quads[2]; const XrCompositionLayerBaseHeader *lp[2];
                double te0 = 0;
                if (P.lock_span) { ra_lock(); te0 = now_s(); }   /* span: from the layer building through xrEndFrame (the swapchains change only under this lock) */
                if (P.made && !P.dead && P.released_once[0] && P.released_once[1]) pic_latch_pose(fs.predictedDisplayTime);
                int nl = pic_build_layers(quads, lp);
                if (nl) { ei.layerCount = (uint32_t)nl; ei.layers = lp; }
                if (!P.lock_span) { ra_lock(); te0 = now_s(); }   /* call: only around xrEndFrame */
                double te1 = now_s(); r = xrEndFrame(g_sess, &ei); double te2 = now_s();
                if (nl && XR_SUCCEEDED(r)) {
                    pthread_mutex_lock(&P.mx); P.layer_frames++; P.layer_total++; pthread_mutex_unlock(&P.mx);
                    if (!P.first_layers_logged) { P.first_layers_logged = 1; vlog("step3: first frame with %d quad layer(s) submitted (%s)", nl, P.colortest ? "COLORTEST" : P.swapeyes ? "eyes swapped" : "normal"); }
                }
                double te3 = now_s(); ra_unlock();
                tm_add(2, (te2 - te1) * 1000.0); held += (te3 - te0) * 1000.0; tm_add(3, held);
                if (XR_SUCCEEDED(r)) { xr_frames++; xr_total++; fails = 0; }
                else vlog("FAILED xrEndFrame: %s", rs(r));
            } else vlog("FAILED xrBeginFrame: %s", rs(r));
            if (fs.predictedDisplayPeriod > 0) period_hz = 1e9 / (double)fs.predictedDisplayPeriod;
        } else vlog("FAILED xrWaitFrame: %s", rs(r));
        if (!XR_SUCCEEDED(r)) {
            if (++fails > 20) { vlog("20 XR failures in a row: giving up on the headset, the game continues flat"); break; }
            struct timespec ts = { 0, 10 * 1000000L }; nanosleep(&ts, NULL);
        }
        double t = now_s();
        if (t - last_log >= 1.0) {
            unsigned g = g_gsp_top_swaps, p = g_vid_presented;
            vlog("rates: xr frames %u in %.2f s (total %u), predicted display period %.1f Hz | game frames %u (flat window presented %u) in the same interval",
                 xr_frames, t - last_log, xr_total, period_hz, g - last_game, p - last_pres);
            {
                unsigned cp[2], sk[VR_SKIP_N], rel, lf, lwn, iwn, xwn, fwn, fwt; double lws, lwm, iws, iwm, xws, xwm, fws, fwm;
                pthread_mutex_lock(&P.mx);
                cp[0] = P.copies[0]; cp[1] = P.copies[1]; memcpy(sk, P.skips, sizeof sk); rel = P.releases; lf = P.layer_frames; lwn = P.lw_n; iwn = P.iw_n;
                lws = P.lw_sum; lwm = P.lw_max; iws = P.iw_sum; iwm = P.iw_max;
                xws = P.xw_sum; xwm = P.xw_max; xwn = P.xw_n; fws = P.fw_sum; fwm = P.fw_max; fwn = P.fw_n; fwt = P.fw_to;
                P.xw_sum = P.xw_max = P.fw_sum = P.fw_max = 0; P.xw_n = P.fw_n = P.fw_to = 0;
                memset(P.copies, 0, sizeof P.copies); memset(P.skips, 0, sizeof P.skips); P.releases = P.layer_frames = 0; P.lw_n = P.iw_n = 0; P.lw_sum = P.lw_max = P.iw_sum = P.iw_max = 0;
                pthread_mutex_unlock(&P.mx);
                if (P.tm[0][2] > 0)
                    vlog("timing: lock %s | xrWaitFrame avg %.3f max %.3f ms | xrBeginFrame avg %.3f max %.3f | xrEndFrame avg %.3f max %.3f | XR-thread lock held per frame avg %.3f max %.3f ms (%.0f frames) | "
                         "present-thread lock wait (acquire/release) avg %.3f max %.3f ms (%u locks) | xr_queue_lock wait (game thread) avg %.3f max %.3f ms (%u) | "
                         "release fence wait avg %.3f max %.3f ms (%u, %u timeouts)", P.lock_span ? "span" : "call",
                         P.tm[0][0] / P.tm[0][2], P.tm[0][1], P.tm[1][2] ? P.tm[1][0] / P.tm[1][2] : 0.0, P.tm[1][1], P.tm[2][2] ? P.tm[2][0] / P.tm[2][2] : 0.0, P.tm[2][1],
                         P.tm[3][2] ? P.tm[3][0] / P.tm[3][2] : 0.0, P.tm[3][1], P.tm[3][2], lwn ? lws / lwn : 0.0, lwm, lwn,
                         xwn ? xws / xwn : 0.0, xwm, xwn, fwn ? fws / fwn : 0.0, fwm, fwn, fwt);
                memset(P.tm, 0, sizeof P.tm);
                if (cp[0] || cp[1] || rel || lf || lwn || iwn || sk[0] || sk[1] || sk[2] || sk[3] || sk[4])
                    vlog("step3: last second: copies sc0 %u sc1 %u, skips no-hires-left %u no-hires-right %u wait-timeout %u acquire-fail %u size-mismatch %u, releases %u, "
                         "frames with layers %u, game-thread %s wait avg %.3f max %.3f ms (%u locks), image wait avg %.3f max %.3f ms (%u)%s",
                         cp[0], cp[1], sk[VR_SKIP_NO_HIRES_L], sk[VR_SKIP_NO_HIRES_R], sk[VR_SKIP_WAIT_TIMEOUT], sk[VR_SKIP_ACQUIRE_FAIL], sk[VR_SKIP_SIZE], rel, lf,
                         g_own ? "xr_queue_lock" : "video_queue_lock",
                         g_own ? (xwn ? xws / xwn : 0.0) : (lwn ? lws / lwn : 0.0), g_own ? xwm : lwm, g_own ? xwn : lwn, iwn ? iws / iwn : 0.0, iwm, iwn, P.dead ? " [picture path DISABLED]" : "");
            }
            xr_frames = 0; last_game = g; last_pres = p; last_log = t;
        }
    }
    g_running = 0;   /* the game thread stops using the swapchains */
    vlog("thread: exiting");
    return NULL;
}

void vr_xr_start(VkInstance inst, VkPhysicalDevice phys, VkDevice dev, uint32_t qfam, int own_queue, uint32_t family_queues) {
    if (!g_active) return;
    g_own = own_queue;
    XrGraphicsBindingVulkan2KHR gb; memset(&gb, 0, sizeof gb);
    gb.type = XR_TYPE_GRAPHICS_BINDING_VULKAN2_KHR; gb.instance = inst; gb.physicalDevice = phys; gb.device = dev; gb.queueFamilyIndex = qfam; gb.queueIndex = own_queue ? 1 : 0;
    XrSessionCreateInfo sci = { XR_TYPE_SESSION_CREATE_INFO }; sci.next = &gb; sci.systemId = g_sys;
    pic_cfg();
    video_queue_lock(); xq_lock(); XrResult r = xrCreateSession(g_inst, &sci, &g_sess); xq_unlock(); video_queue_unlock();
    if (r != XR_SUCCESS) { vlog("step2: FAILED xrCreateSession: %s", rs(r)); g_sess = XR_NULL_HANDLE; vr_xr_abort(); return; }
    vlog("step2: xrCreateSession OK (queue family %u, queue %u)", qfam, own_queue ? 1u : 0u);
    {   const char *qe = getenv("PWR_VR_QUEUE"); int req = qe && qe[0];
        if (own_queue) vlog("queue mode: own (%s; session on queue family %u index 1, family has %u queues); game thread takes xr_queue_lock around swapchain acquire/wait/release)", req ? "requested" : "default", qfam, family_queues);
        else vlog("queue mode: shared (%s; session on queue family %u index 0, family has %u queue%s)", req ? "requested" : "fallback, no second queue", qfam, family_queues, family_queues == 1 ? "" : "s"); }
    XrReferenceSpaceCreateInfo rc = { XR_TYPE_REFERENCE_SPACE_CREATE_INFO }; rc.poseInReferenceSpace.orientation.w = 1.0f;
    rc.referenceSpaceType = XR_REFERENCE_SPACE_TYPE_LOCAL;
    r = xrCreateReferenceSpace(g_sess, &rc, &g_space);
    if (r != XR_SUCCESS) {
        vlog("step2: LOCAL reference space failed: %s; trying STAGE", rs(r));
        rc.referenceSpaceType = XR_REFERENCE_SPACE_TYPE_STAGE; r = xrCreateReferenceSpace(g_sess, &rc, &g_space);
        if (r != XR_SUCCESS) { vlog("step2: FAILED STAGE reference space: %s", rs(r)); g_space = XR_NULL_HANDLE; xrDestroySession(g_sess); g_sess = XR_NULL_HANDLE; vr_xr_abort(); return; }
        vlog("step2: reference space STAGE OK");
    } else vlog("step2: reference space LOCAL OK");
    {   /* step 3: VIEW space for the initial head pose; a failure only means the fallback quad pose */
        XrReferenceSpaceCreateInfo hc = { XR_TYPE_REFERENCE_SPACE_CREATE_INFO }; hc.poseInReferenceSpace.orientation.w = 1.0f; hc.referenceSpaceType = XR_REFERENCE_SPACE_TYPE_VIEW;
        XrResult hr = xrCreateReferenceSpace(g_sess, &hc, &g_head_space);
        if (hr != XR_SUCCESS) { g_head_space = XR_NULL_HANDLE; vlog("step3: VIEW reference space failed: %s (the quad gets a fixed pose)", rs(hr)); }
        pic_cfg(); P.phys = phys;
        vlog("step3: mode %s, swapeyes %d, PWR_VR_SWAPFMT %s, quad width %.2f m, height %.2f m, distance %.2f m", P.colortest ? "COLORTEST" : "normal", P.swapeyes,
             P.want_srgb ? "srgb" : "unorm", P.quad_w, P.quad_w * 240.0f / 400.0f, P.quad_dist);   /* the real formats are logged when the swapchains are made */
    }
    g_stop = 0;
    if (pthread_create(&g_thr, NULL, xr_thread, NULL)) {
        vlog("step2: FAILED to start the XR thread");
        xrDestroySpace(g_space); g_space = XR_NULL_HANDLE; xrDestroySession(g_sess); g_sess = XR_NULL_HANDLE; vr_xr_abort(); return;
    }
    g_thr_started = 1;
    vlog("step2: XR thread started (empty frames, layerCount 0; the game loop is not paced by it)");
}

void vr_xr_shutdown(void) {
    if (!g_inst) return;
    if (g_thr_started) { g_stop = 1; pthread_join(g_thr, NULL); g_thr_started = 0; vlog("shutdown: XR thread joined"); }
    g_running = 0;
    if (g_sess) { video_queue_lock(); g_gv = 1; xq_lock(); P.dead = 1; pic_destroy_locked(); xq_unlock(); g_gv = 0; video_queue_unlock(); }   /* swapchains before the session; nothing stays acquired */
    if (g_head_space) { XrResult r = xrDestroySpace(g_head_space); g_head_space = XR_NULL_HANDLE; vlog("shutdown: xrDestroySpace(view): %s", rs(r)); }
    if (g_space) { XrResult r = xrDestroySpace(g_space); g_space = XR_NULL_HANDLE; vlog("shutdown: xrDestroySpace: %s", rs(r)); }
    if (g_sess) { ra_lock(); XrResult r = xrDestroySession(g_sess); ra_unlock(); g_sess = XR_NULL_HANDLE; vlog("shutdown: xrDestroySession: %s", rs(r)); }
    XrResult r = xrDestroyInstance(g_inst); g_inst = XR_NULL_HANDLE; g_active = 0;
    vlog("shutdown: xrDestroyInstance: %s", rs(r));
}
