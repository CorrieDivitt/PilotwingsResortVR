/* VR F3-host steps 1-3: OpenXR host on the runtime's Vulkan (see vr_xr.c). Everything here is inert unless PWR_VR=1. */
#ifndef PWR_VR_XR_H
#define PWR_VR_XR_H
#include <vulkan/vulkan.h>

int vr_xr_enabled(void);   /* PWR_VR=1 */
int vr_xr_init(void);      /* step 1: load the runtime, instance, system, requirements, views, blend modes; 0 = ok */
VkResult vr_xr_create_vk_instance(const VkInstanceCreateInfo *ci, VkInstance *out);   /* xrCreateVulkanInstanceKHR; VK_SUCCESS = ok */
VkPhysicalDevice vr_xr_graphics_device(VkInstance inst);   /* xrGetVulkanGraphicsDevice2KHR; NULL on failure */
VkResult vr_xr_create_vk_device(VkPhysicalDevice phys, const VkDeviceCreateInfo *ci, VkDevice *out);   /* xrCreateVulkanDeviceKHR */
int vr_xr_want_own_queue(void);   /* PWR_VR_QUEUE=own: the session gets its own VkQueue (queue index 1 of our graphics family); default shared */
int vr_xr_own_queue(void);        /* 1 once the session was created on its own queue */
void vr_xr_note_fence_wait(double ms, int timed_out);   /* own queue: the game thread's wait for the submit fence before xrReleaseSwapchainImage */
void vr_xr_start(VkInstance inst, VkPhysicalDevice phys, VkDevice dev, uint32_t qfam, int own_queue, uint32_t family_queues);   /* session, space, XR thread */
void vr_xr_abort(void);    /* give up before the session exists: destroy the XrInstance, stay flat */
void vr_xr_shutdown(void); /* stop the thread, destroy session and instance (before the device goes away) */

/* step 3: the game's top-screen eye images on world-locked quad layers. The GAME thread owns the swapchains (video_frame, inside the
   scan-out lock window); the XR thread only reads them under video_queue_lock when it builds the layers. All inert unless PWR_VR=1. */
enum { VR_SKIP_NO_HIRES_L, VR_SKIP_NO_HIRES_R, VR_SKIP_WAIT_TIMEOUT, VR_SKIP_ACQUIRE_FAIL, VR_SKIP_SIZE, VR_SKIP_N };
int vr_xr_pic_enabled(void);   /* picture path alive and the session running (cheap) */
int vr_xr_colortest(void);     /* PWR_VR_COLORTEST=1 */
void vr_xr_pic_note_source(int eye, uint32_t addr, int slot, uint32_t w, uint32_t h);   /* logs a change of an eye's source; w == 0: no hi-res image */
void vr_xr_pic_skip(int reason);   /* count a skipped frame (VR_SKIP_*) */
/* creates/recreates the swapchains for w x h, acquires and waits (100 ms) for one image of each; 0 = ok, out[eye] are the images to
   copy into (transition from UNDEFINED, leave in COLOR_ATTACHMENT_OPTIMAL). Non-zero: skipped (counted) or picture path disabled. */
int vr_xr_pic_acquire(uint32_t w, uint32_t h, VkImage out[2]);
int vr_xr_pic_blit(int eye);   /* after a successful acquire: 1 = fill swapchain `eye` with vkCmdBlitImage (its format is not RGBA8), 0 = raw vkCmdCopyImage */
void vr_xr_pic_release(void);  /* after the vkQueueSubmit that recorded the copies: xrReleaseSwapchainImage for each image */
#endif
