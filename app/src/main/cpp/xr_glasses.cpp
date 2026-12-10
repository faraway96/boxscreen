// SPDX-License-Identifier: MIT
//
// BoxScreen glasses-mode OpenXR client.
//
// Renders the BoxScreen virtual display into a world-locked quad using the
// MONADO CV10 runtime. The virtual display writes into a SurfaceTexture whose
// external GL texture is created inside the OpenXR EGL context, so the capture
// path is zero-copy: VirtualDisplay -> SurfaceTexture -> GL_TEXTURE_EXTERNAL_OES
// -> XR swapchain -> XR composition layer.

#include <android/log.h>
#include <jni.h>

// EGL must be included before openxr_platform.h: the Android GLES binding struct
// embeds EGLDisplay/EGLConfig/EGLContext, and openxr_platform.h does not pull in
// the EGL headers itself.
#include <EGL/egl.h>
#include <EGL/eglext.h>
#include <GLES3/gl3.h>
#include <GLES2/gl2ext.h>

#define XR_USE_PLATFORM_ANDROID
#define XR_USE_GRAPHICS_API_OPENGL_ES

#include <openxr/openxr.h>
#include <openxr/openxr_platform.h>

#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>
#include <algorithm>

#define LOG_TAG "BoxScreenXR"
#define LOGI(...) __android_log_print(ANDROID_LOG_INFO, LOG_TAG, __VA_ARGS__)
#define LOGW(...) __android_log_print(ANDROID_LOG_WARN, LOG_TAG, __VA_ARGS__)
#define LOGE(...) __android_log_print(ANDROID_LOG_ERROR, LOG_TAG, __VA_ARGS__)

namespace {

constexpr int kMaxSwapchainImages = 8;
constexpr XrSessionState kSessionUnknown = XR_SESSION_STATE_UNKNOWN;

std::mutex g_error_mutex;
std::string g_last_error;

void
set_error(const std::string &message)
{
	std::lock_guard<std::mutex> lock(g_error_mutex);
	g_last_error = message;
	LOGE("%s", message.c_str());
}

std::string
get_error()
{
	std::lock_guard<std::mutex> lock(g_error_mutex);
	return g_last_error;
}

const char *
xr_result_name(XrResult r)
{
	switch (r) {
	case XR_SUCCESS: return "XR_SUCCESS";
	case XR_TIMEOUT_EXPIRED: return "XR_TIMEOUT_EXPIRED";
	case XR_SESSION_LOSS_PENDING: return "XR_SESSION_LOSS_PENDING";
	case XR_EVENT_UNAVAILABLE: return "XR_EVENT_UNAVAILABLE";
	case XR_ERROR_RUNTIME_FAILURE: return "XR_ERROR_RUNTIME_FAILURE";
	case XR_ERROR_RUNTIME_UNAVAILABLE: return "XR_ERROR_RUNTIME_UNAVAILABLE";
	case XR_ERROR_HANDLE_INVALID: return "XR_ERROR_HANDLE_INVALID";
	case XR_ERROR_INSTANCE_LOST: return "XR_ERROR_INSTANCE_LOST";
	case XR_ERROR_FUNCTION_UNSUPPORTED: return "XR_ERROR_FUNCTION_UNSUPPORTED";
	case XR_ERROR_FEATURE_UNSUPPORTED: return "XR_ERROR_FEATURE_UNSUPPORTED";
	case XR_ERROR_VALIDATION_FAILURE: return "XR_ERROR_VALIDATION_FAILURE";
	case XR_ERROR_EXTENSION_NOT_PRESENT: return "XR_ERROR_EXTENSION_NOT_PRESENT";
	case XR_ERROR_SWAPCHAIN_FORMAT_UNSUPPORTED: return "XR_ERROR_SWAPCHAIN_FORMAT_UNSUPPORTED";
	case XR_ERROR_GRAPHICS_DEVICE_INVALID: return "XR_ERROR_GRAPHICS_DEVICE_INVALID";
	case XR_ERROR_API_VERSION_UNSUPPORTED: return "XR_ERROR_API_VERSION_UNSUPPORTED";
	case XR_ERROR_INITIALIZATION_FAILED: return "XR_ERROR_INITIALIZATION_FAILED";
	case XR_ERROR_PATH_UNSUPPORTED: return "XR_ERROR_PATH_UNSUPPORTED";
	case XR_ERROR_CALL_ORDER_INVALID: return "XR_ERROR_CALL_ORDER_INVALID";
	case XR_ERROR_SIZE_INSUFFICIENT: return "XR_ERROR_SIZE_INSUFFICIENT";
	case XR_ERROR_SESSION_NOT_RUNNING: return "XR_ERROR_SESSION_NOT_RUNNING";
	case XR_ERROR_SESSION_LOST: return "XR_ERROR_SESSION_LOST";
	case XR_ERROR_SYSTEM_INVALID: return "XR_ERROR_SYSTEM_INVALID";
	case XR_ERROR_FORM_FACTOR_UNAVAILABLE: return "XR_ERROR_FORM_FACTOR_UNAVAILABLE";
	case XR_ERROR_FORM_FACTOR_UNSUPPORTED: return "XR_ERROR_FORM_FACTOR_UNSUPPORTED";
	case XR_ERROR_FILE_ACCESS_ERROR: return "XR_ERROR_FILE_ACCESS_ERROR";
	case XR_ERROR_PERMISSION_INSUFFICIENT: return "XR_ERROR_PERMISSION_INSUFFICIENT";
	default: return "XR_ERROR_<other>";
	}
}

/**
 * "XR_ERROR_<other>(-52)" style text. The runtime can return codes this table does
 * not name (for example a vendor error), and losing the number makes the log
 * impossible to diagnose.
 */
std::string
describe_result(XrResult r)
{
	char buf[96];
	snprintf(buf, sizeof(buf), "%s(%d)", xr_result_name(r), static_cast<int>(r));
	return std::string(buf);
}

XrQuaternionf
quat_multiply(const XrQuaternionf &a, const XrQuaternionf &b)
{
	XrQuaternionf out;
	out.w = a.w * b.w - a.x * b.x - a.y * b.y - a.z * b.z;
	out.x = a.w * b.x + a.x * b.w + a.y * b.z - a.z * b.y;
	out.y = a.w * b.y - a.x * b.z + a.y * b.w + a.z * b.x;
	out.z = a.w * b.z + a.x * b.y - a.y * b.x + a.z * b.w;
	return out;
}

XrVector3f
quat_rotate(const XrQuaternionf &q, const XrVector3f &v)
{
	// v' = v + 2 * q.xyz x (q.xyz x v + q.w * v)
	const float tx = q.y * v.z - q.z * v.y + q.w * v.x;
	const float ty = q.z * v.x - q.x * v.z + q.w * v.y;
	const float tz = q.x * v.y - q.y * v.x + q.w * v.z;
	XrVector3f out;
	out.x = v.x + 2.0f * (q.y * tz - q.z * ty);
	out.y = v.y + 2.0f * (q.z * tx - q.x * tz);
	out.z = v.z + 2.0f * (q.x * ty - q.y * tx);
	return out;
}

/** out = a * b for rigid transforms (parent * child). */
XrPosef
pose_multiply(const XrPosef &a, const XrPosef &b)
{
	XrPosef out;
	out.orientation = quat_multiply(a.orientation, b.orientation);
	const XrVector3f rotated = quat_rotate(a.orientation, b.position);
	out.position.x = a.position.x + rotated.x;
	out.position.y = a.position.y + rotated.y;
	out.position.z = a.position.z + rotated.z;
	return out;
}

int64_t
now_ns()
{
	return std::chrono::duration_cast<std::chrono::nanoseconds>(
	           std::chrono::steady_clock::now().time_since_epoch())
	    .count();
}

// ---------------------------------------------------------------------------
// GL
// ---------------------------------------------------------------------------

const char *kVertexShader = R"GLSL(#version 300 es
in vec2 aPos;
in vec2 aUv;
uniform mat4 uTexMatrix;
out vec2 vUv;
void main() {
	vUv = (uTexMatrix * vec4(aUv, 0.0, 1.0)).xy;
	// The quad layer supplies placement; this pass only fills the buffer.
	gl_Position = vec4(aPos, 0.0, 1.0);
}
)GLSL";

const char *kFragmentShader = R"GLSL(#version 300 es
#extension GL_OES_EGL_image_external_essl3 : require
precision mediump float;
uniform samplerExternalOES uTex;
in vec2 vUv;
out vec4 oColor;
void main() {
	// The desktop arrives pre-composited by SurfaceFlinger, so it is already opaque
	// and correctly coloured; forcing alpha to 1 keeps the quad from blending the
	// panel against whatever the runtime puts behind it.
	oColor = vec4(texture(uTex, vUv).rgb, 1.0);
}
)GLSL";

GLuint
compile_shader(GLenum type, const char *source, const char *label)
{
	GLuint shader = glCreateShader(type);
	if (shader == 0) {
		set_error(std::string("glCreateShader failed for ") + label);
		return 0;
	}
	glShaderSource(shader, 1, &source, nullptr);
	glCompileShader(shader);
	GLint ok = 0;
	glGetShaderiv(shader, GL_COMPILE_STATUS, &ok);
	if (!ok) {
		char log[1024] = {};
		glGetShaderInfoLog(shader, sizeof(log) - 1, nullptr, log);
		set_error(std::string(label) + " compile failed: " + log);
		glDeleteShader(shader);
		return 0;
	}
	return shader;
}

// ---------------------------------------------------------------------------
// SurfaceTexture bridge (JNI calls into android.graphics.SurfaceTexture)
// ---------------------------------------------------------------------------

struct SurfaceTextureBridge
{
	JavaVM *vm = nullptr;
	jclass cls = nullptr;
	jmethodID update_tex_image = nullptr;
	jmethodID get_transform_matrix = nullptr;
	jobject object = nullptr;

	bool
	prepare(JNIEnv *env)
	{
		if (cls != nullptr) {
			return true;
		}
		jclass local = env->FindClass("android/graphics/SurfaceTexture");
		if (local == nullptr) {
			env->ExceptionClear();
			set_error("android/graphics/SurfaceTexture is unavailable");
			return false;
		}
		cls = static_cast<jclass>(env->NewGlobalRef(local));
		env->DeleteLocalRef(local);
		update_tex_image = env->GetMethodID(cls, "updateTexImage", "()V");
		get_transform_matrix = env->GetMethodID(cls, "getTransformMatrix", "([F)V");
		if (update_tex_image == nullptr || get_transform_matrix == nullptr) {
			env->ExceptionClear();
			set_error("SurfaceTexture method lookup failed");
			return false;
		}
		return true;
	}

	void
	set_object(JNIEnv *env, jobject st)
	{
		if (object != nullptr) {
			env->DeleteGlobalRef(object);
			object = nullptr;
		}
		if (st != nullptr) {
			object = env->NewGlobalRef(st);
		}
	}

	void
	release(JNIEnv *env)
	{
		if (object != nullptr) {
			env->DeleteGlobalRef(object);
			object = nullptr;
		}
		if (cls != nullptr) {
			env->DeleteGlobalRef(cls);
			cls = nullptr;
		}
	}
};

// ---------------------------------------------------------------------------
// GlassesClient
// ---------------------------------------------------------------------------

class GlassesClient
{
public:
	~GlassesClient() { stop(); }

	bool
	start(JNIEnv *env, jobject activity)
	{
		if (env == nullptr) {
			set_error("start called without a JNIEnv");
			return false;
		}
		if (env->GetJavaVM(&vm) != JNI_OK || vm == nullptr) {
			set_error("cannot obtain the JavaVM");
			return false;
		}
		bridge.vm = vm;
		if (!bridge.prepare(env)) {
			return false;
		}
		activity_ref = env->NewGlobalRef(activity);
		if (activity_ref == nullptr) {
			set_error("cannot hold the Activity reference");
			return false;
		}

		running.store(true);

		std::unique_lock<std::mutex> lock(source_mutex);
		thread = std::thread([this] { thread_main(); });
		const bool ready = source_cv.wait_for(lock, std::chrono::seconds(30),
		                                      [this] { return source_ready || startup_failed; });
		lock.unlock();

		if (!ready || !source_ready) {
			set_error(get_error().empty() ? "timed out creating the OpenXR session" : get_error());
			running.store(false);
			if (thread.joinable()) {
				thread.join();
			}
			release_activity(env);
			return false;
		}
		return true;
	}

	void
	stop()
	{
		running.store(false);
		if (thread.joinable()) {
			thread.join();
		}
		std::lock_guard<std::mutex> lock(client_mutex);
		JNIEnv *env = nullptr;
		bool attached = false;
		if (vm != nullptr) {
			if (vm->GetEnv(reinterpret_cast<void **>(&env), JNI_VERSION_1_6) == JNI_EDETACHED) {
				if (vm->AttachCurrentThread(&env, nullptr) == JNI_OK) {
					attached = true;
				}
			}
		}
		if (env != nullptr) {
			bridge.release(env);
			release_activity(env);
		}
		if (attached) {
			vm->DetachCurrentThread();
		}
	}

	void
	attach_surface_texture(JNIEnv *env)
	{
		std::lock_guard<std::mutex> lock(client_mutex);
		bridge.set_object(env, surface_texture);
	}

	// Human-factors bounds. Sources: ISO 9241-303 recommends 35"-40" vertical
	// viewing distance for a desktop display; Apple Vision Pro and Quest desktop
	// defaults land at 28-45 degrees horizontal subtended angle. Below 1.2 m the
	// virtual display becomes hard to scan; beyond 4 m the CV10 panel resolution
	// (2240x2240 per eye) stops supporting readable text.
	static constexpr float kMinDistanceM = 1.2f;
	static constexpr float kMaxDistanceM = 4.0f;
	static constexpr float kDefaultDistanceM = 2.0f;
	static constexpr float kMinHorizontalFovDeg = 28.0f;
	static constexpr float kMaxHorizontalFovDeg = 45.0f;
	static constexpr float kDefaultHorizontalFovDeg = 38.0f;
	static constexpr float kVerticalOffsetM = -0.04f;

	/**
	 * Places the world-locked screen.
	 *
	 * @param aspectRatio virtual display width / height; drives the physical size
	 * @param distanceM   requested viewing distance, clamped to kMin/kMaxDistanceM
	 * @param horizontalFovDeg requested subtended angle, clamped to kMin/kMaxHorizontalFovDeg
	 * @param yawDeg      yaw offset for a side-by-side position
	 */
	void
	set_screen(float aspectRatio, float distanceM, float horizontalFovDeg, float yawDeg)
	{
		const float aspect = std::isfinite(aspectRatio) && aspectRatio > 0.1f ? aspectRatio : 16.0f / 9.0f;
		const float distance = std::clamp(distanceM > 0.0f ? distanceM : kDefaultDistanceM,
		                                  kMinDistanceM, kMaxDistanceM);
		const float fov_deg = std::clamp(horizontalFovDeg > 0.0f ? horizontalFovDeg : kDefaultHorizontalFovDeg,
		                                 kMinHorizontalFovDeg, kMaxHorizontalFovDeg);

		// width = 2 * d * tan(fov/2); height follows from the display aspect ratio.
		const float half_fov_rad = (fov_deg * 0.5f) * 3.14159265358979f / 180.0f;
		const float width_m = 2.0f * distance * std::tan(half_fov_rad);
		const float height_m = width_m / aspect;

		screen_aspect.store(aspect);
		screen_distance_m.store(distance);
		screen_width_m.store(width_m);
		screen_height_m.store(height_m);
		screen_fov_deg.store(fov_deg);
		screen_yaw_deg.store(yawDeg);
		LOGI("screen geometry: aspect=%.3f distance=%.2fm fov=%.1fdeg size=%.2fx%.2fm",
		     aspect, distance, fov_deg, width_m, height_m);
	}

	/** Re-centres the panel on the current head direction on the next frame. */
	void
	request_recenter()
	{
		recenter_requested.store(true);
	}

	/** width, height, distance, fov in that order. */
	void
	screen_geometry(float out[4]) const
	{
		out[0] = screen_width_m.load();
		out[1] = screen_height_m.load();
		out[2] = screen_distance_m.load();
		out[3] = screen_fov_deg.load();
	}

	std::string
	stats()
	{
		char buf[320];
		const long long rendered = frames_rendered.load();
		const int64_t start = stats_start_ns.load();
		const double seconds = start == 0 ? 0.0 : static_cast<double>(now_ns() - start) / 1e9;
		const double fps = seconds > 0.5 ? static_cast<double>(rendered) / seconds : 0.0;
		snprintf(buf, sizeof(buf), "state=%s frames=%lld fps=%.1f eye=%dx%d tex=%u",
		         session_state_name(session_state.load()), rendered, fps, quad_width.load(),
		         quad_height.load(), static_cast<unsigned>(source_texture.load()));
		return std::string(buf);
	}

	static const char *
	session_state_name(XrSessionState state)
	{
		switch (state) {
		case XR_SESSION_STATE_IDLE: return "IDLE";
		case XR_SESSION_STATE_READY: return "READY";
		case XR_SESSION_STATE_SYNCHRONIZED: return "SYNCHRONIZED";
		case XR_SESSION_STATE_VISIBLE: return "VISIBLE";
		case XR_SESSION_STATE_FOCUSED: return "FOCUSED";
		case XR_SESSION_STATE_STOPPING: return "STOPPING";
		case XR_SESSION_STATE_EXITING: return "EXITING";
		case XR_SESSION_STATE_LOSS_PENDING: return "LOSS_PENDING";
		default: return "UNKNOWN";
		}
	}

	void
	set_requested_size(int width, int height)
	{
		requested_width.store(width > 0 ? width : 1920);
		requested_height.store(height > 0 ? height : 1080);
	}

	jobject surface_texture_ref() const { return surface_texture; }
	GLuint source_texture_id() const { return source_texture.load(); }
	int swapchain_width_px() const { return quad_width.load(); }
	int swapchain_height_px() const { return quad_height.load(); }

/** Copies the last sampled remote-pointer state out under the lock. */
void
pointer_state(float out[6])
{
std::lock_guard<std::mutex> lock(pointer_mutex);
out[0] = pointer_u;
out[1] = pointer_v;
out[2] = pointer_visible ? 1.0f : 0.0f;
out[3] = pointer_click ? 1.0f : 0.0f;
out[4] = pointer_back ? 1.0f : 0.0f;
out[5] = pointer_menu ? 1.0f : 0.0f;
}

private:
	void
	release_activity(JNIEnv *env)
	{
		if (activity_ref != nullptr) {
			env->DeleteGlobalRef(activity_ref);
			activity_ref = nullptr;
		}
	}

	void
	notify_result(bool success)
	{
		{
			std::lock_guard<std::mutex> lock(source_mutex);
			source_ready = success;
			startup_failed = !success;
		}
		source_cv.notify_all();
	}

	void
	thread_main()
	{
		JNIEnv *env = nullptr;
		bool attached = false;
		if (vm->GetEnv(reinterpret_cast<void **>(&env), JNI_VERSION_1_6) == JNI_EDETACHED) {
			if (vm->AttachCurrentThread(&env, nullptr) == JNI_OK) {
				attached = true;
			}
		}
		if (env == nullptr) {
			set_error("the render thread could not attach to the JVM");
			running.store(false);
			notify_result(false);
			return;
		}

		const bool ok = init_all(env);
		notify_result(ok);
		if (ok) {
			render_loop(env);
		}
		teardown();
		if (attached) {
			vm->DetachCurrentThread();
		}
		running.store(false);
	}

	bool
	init_all(JNIEnv *env)
	{
		// Order matters: on Android the loader cannot resolve the runtime broker
		// until it has been handed the JavaVM and Activity through
		// xrInitializeLoaderKHR. Calling xrEnumerateInstanceExtensionProperties
		// before this fails with "LoadRuntime cannot run because
		// xrInitializeLoaderKHR was not successfully called".
		const bool ready = init_loader(env) && init_instance() && init_egl() &&
		                   init_source_texture(env) && init_session() && init_swapchain() && init_gl();
		if (ready) {
			// Input is optional: a runtime that refuses the action set must still
			// leave a working display, so the result is logged but not fatal.
			init_input();
		}
		return ready;
	}

	/**
	 * Android-specific loader initialization (XR_KHR_loader_init_android).
	 *
	 * The loader needs the application's JavaVM and Context so it can query the
	 * Khronos runtime broker for the selected runtime and load it into this
	 * process. Without this call every subsequent call fails.
	 */
	bool
	init_loader(JNIEnv *env)
	{
		PFN_xrVoidFunction raw = nullptr;
		XrResult r = xrGetInstanceProcAddr(XR_NULL_HANDLE, "xrInitializeLoaderKHR", &raw);
		if (XR_FAILED(r) || raw == nullptr) {
			set_error(std::string("xrInitializeLoaderKHR is unavailable -> ") + describe_result(r));
			return false;
		}
		auto initialize = reinterpret_cast<PFN_xrInitializeLoaderKHR>(raw);

		XrLoaderInitInfoAndroidKHR android_info{XR_TYPE_LOADER_INIT_INFO_ANDROID_KHR};
		android_info.applicationVM = vm;
		android_info.applicationContext = activity_ref;

		r = initialize(reinterpret_cast<const XrLoaderInitInfoBaseHeaderKHR *>(&android_info));
		if (XR_FAILED(r)) {
			set_error(std::string("xrInitializeLoaderKHR -> ") + describe_result(r) +
			          " (is a runtime selected in the OpenXR Runtime Broker?)");
			return false;
		}
		LOGI("loader initialized with the JavaVM and the Activity context");
		return true;
	}

	bool
	init_instance()
	{
		uint32_t ext_count = 0;
		XrResult r = xrEnumerateInstanceExtensionProperties(nullptr, 0, &ext_count, nullptr);
		if (XR_FAILED(r)) {
			set_error(std::string("xrEnumerateInstanceExtensionProperties -> ") + describe_result(r));
			return false;
		}
		std::vector<XrExtensionProperties> exts(ext_count, {XR_TYPE_EXTENSION_PROPERTIES});
		if (ext_count > 0) {
			r = xrEnumerateInstanceExtensionProperties(nullptr, ext_count, &ext_count, exts.data());
			if (XR_FAILED(r)) {
				set_error(std::string("extension enumeration -> ") + describe_result(r));
				return false;
			}
		}

		bool has_create = false;
		bool has_es = false;
		std::string available;
		for (uint32_t i = 0; i < ext_count; ++i) {
			available += exts[i].extensionName;
			available += ' ';
			if (std::strcmp(exts[i].extensionName, XR_KHR_ANDROID_CREATE_INSTANCE_EXTENSION_NAME) == 0) {
				has_create = true;
			}
			if (std::strcmp(exts[i].extensionName, XR_KHR_OPENGL_ES_ENABLE_EXTENSION_NAME) == 0) {
				has_es = true;
			}
		}
		LOGI("runtime instance extensions: %s", available.c_str());

		if (!has_es) {
			set_error("the runtime does not expose XR_KHR_opengl_es_enable");
			return false;
		}
		if (!has_create) {
			set_error("the runtime does not expose XR_KHR_android_create_instance");
			return false;
		}

		const char *enabled[2] = {
		    XR_KHR_OPENGL_ES_ENABLE_EXTENSION_NAME,
		    XR_KHR_ANDROID_CREATE_INSTANCE_EXTENSION_NAME,
		};

		XrInstanceCreateInfoAndroidKHR android_info{XR_TYPE_INSTANCE_CREATE_INFO_ANDROID_KHR};
		android_info.applicationVM = vm;
		android_info.applicationActivity = activity_ref;

		XrInstanceCreateInfo create_info{XR_TYPE_INSTANCE_CREATE_INFO};
		create_info.next = &android_info;
		create_info.enabledExtensionCount = 2;
		create_info.enabledExtensionNames = enabled;
		std::strncpy(create_info.applicationInfo.applicationName, "BoxScreen",
		             XR_MAX_APPLICATION_NAME_SIZE - 1);
		create_info.applicationInfo.applicationVersion = 1;
		std::strncpy(create_info.applicationInfo.engineName, "BoxScreen", XR_MAX_ENGINE_NAME_SIZE - 1);
		create_info.applicationInfo.engineVersion = 1;
		create_info.applicationInfo.apiVersion = XR_API_VERSION_1_0;

		r = xrCreateInstance(&create_info, &instance);
		if (XR_FAILED(r)) {
			set_error(std::string("xrCreateInstance -> ") + describe_result(r) +
			          " (is Monado CV10 selected in the OpenXR Runtime Broker?)");
			return false;
		}

		XrInstanceProperties props{XR_TYPE_INSTANCE_PROPERTIES};
		if (XR_SUCCEEDED(xrGetInstanceProperties(instance, &props))) {
			LOGI("runtime: %s %u.%u.%u", props.runtimeName, XR_VERSION_MAJOR(props.runtimeVersion),
			     XR_VERSION_MINOR(props.runtimeVersion), XR_VERSION_PATCH(props.runtimeVersion));
		}

		XrSystemGetInfo system_info{XR_TYPE_SYSTEM_GET_INFO};
		system_info.formFactor = XR_FORM_FACTOR_HEAD_MOUNTED_DISPLAY;
		r = xrGetSystem(instance, &system_info, &system_id);
		if (XR_FAILED(r)) {
			set_error(std::string("xrGetSystem -> ") + describe_result(r) +
			          " (is the CV10 connected and its USB access granted?)");
			return false;
		}

		XrSystemProperties sys_props{XR_TYPE_SYSTEM_PROPERTIES};
		if (XR_SUCCEEDED(xrGetSystemProperties(instance, system_id, &sys_props))) {
			LOGI("system name='%s' maxSwapchain=%ux%u", sys_props.systemName,
			     sys_props.graphicsProperties.maxSwapchainImageWidth,
			     sys_props.graphicsProperties.maxSwapchainImageHeight);
			max_swapchain_width.store(static_cast<int>(sys_props.graphicsProperties.maxSwapchainImageWidth));
			max_swapchain_height.store(static_cast<int>(sys_props.graphicsProperties.maxSwapchainImageHeight));
		}

		PFN_xrVoidFunction raw = nullptr;
		r = xrGetInstanceProcAddr(instance, "xrGetOpenGLESGraphicsRequirementsKHR", &raw);
		if (XR_FAILED(r) || raw == nullptr) {
			set_error(std::string("xrGetOpenGLESGraphicsRequirementsKHR -> ") + describe_result(r));
			return false;
		}
		fn_get_gles_requirements = reinterpret_cast<PFN_xrGetOpenGLESGraphicsRequirementsKHR>(raw);
		return true;
	}

	bool
	init_egl()
	{
		XrGraphicsRequirementsOpenGLESKHR requirements{XR_TYPE_GRAPHICS_REQUIREMENTS_OPENGL_ES_KHR};
		const XrResult r = fn_get_gles_requirements(instance, system_id, &requirements);
		if (XR_FAILED(r)) {
			set_error(std::string("xrGetOpenGLESGraphicsRequirementsKHR call -> ") + describe_result(r));
			return false;
		}

		egl_display = eglGetDisplay(EGL_DEFAULT_DISPLAY);
		if (egl_display == EGL_NO_DISPLAY) {
			set_error("eglGetDisplay failed");
			return false;
		}
		EGLint major = 0;
		EGLint minor = 0;
		if (!eglInitialize(egl_display, &major, &minor)) {
			set_error("eglInitialize failed");
			return false;
		}
		LOGI("EGL %d.%d", major, minor);

		const EGLint config_attribs[] = {
		    EGL_RENDERABLE_TYPE, EGL_OPENGL_ES3_BIT_KHR,
		    EGL_SURFACE_TYPE,    EGL_PBUFFER_BIT,
		    EGL_RED_SIZE,        8,
		    EGL_GREEN_SIZE,      8,
		    EGL_BLUE_SIZE,       8,
		    EGL_ALPHA_SIZE,      8,
		    EGL_NONE,
		};
		EGLint config_count = 0;
		if (!eglChooseConfig(egl_display, config_attribs, &egl_config, 1, &config_count) || config_count < 1 ||
		    egl_config == nullptr) {
			set_error("no EGLConfig supporting OpenGL ES 3");
			return false;
		}

		const EGLint context_attribs[] = {EGL_CONTEXT_CLIENT_VERSION, 3, EGL_NONE};
		egl_context = eglCreateContext(egl_display, egl_config, EGL_NO_CONTEXT, context_attribs);
		if (egl_context == EGL_NO_CONTEXT) {
			set_error("eglCreateContext failed");
			return false;
		}

		const EGLint surface_attribs[] = {EGL_WIDTH, 16, EGL_HEIGHT, 16, EGL_NONE};
		egl_surface = eglCreatePbufferSurface(egl_display, egl_config, surface_attribs);
		if (egl_surface == EGL_NO_SURFACE) {
			set_error("eglCreatePbufferSurface failed");
			return false;
		}
		if (!eglMakeCurrent(egl_display, egl_surface, egl_surface, egl_context)) {
			set_error("eglMakeCurrent failed");
			return false;
		}
		LOGI("GLES %s", reinterpret_cast<const char *>(glGetString(GL_VERSION)));
		return true;
	}

	bool
	init_source_texture(JNIEnv *env)
	{
		GLuint texture = 0;
		glGenTextures(1, &texture);
		if (texture == 0) {
			set_error("glGenTextures failed for the virtual display source texture");
			return false;
		}
		glBindTexture(GL_TEXTURE_EXTERNAL_OES, texture);
		glTexParameteri(GL_TEXTURE_EXTERNAL_OES, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
		glTexParameteri(GL_TEXTURE_EXTERNAL_OES, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
		glTexParameteri(GL_TEXTURE_EXTERNAL_OES, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
		glTexParameteri(GL_TEXTURE_EXTERNAL_OES, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
		glBindTexture(GL_TEXTURE_EXTERNAL_OES, 0);

		// The SurfaceTexture has to be constructed on the thread that owns the
		// GL context, otherwise it cannot attach to the new external texture.
		// Java receives it through nativeSurfaceTexture() and wraps it in a
		// Surface for the virtual display.
		jclass st_class = env->FindClass("android/graphics/SurfaceTexture");
		if (st_class == nullptr) {
			env->ExceptionClear();
			set_error("android.graphics.SurfaceTexture is unavailable");
			return false;
		}
		jmethodID ctor = env->GetMethodID(st_class, "<init>", "(I)V");
		if (ctor == nullptr) {
			env->ExceptionClear();
			set_error("SurfaceTexture(int) constructor is unavailable");
			return false;
		}
		jobject local = env->NewObject(st_class, ctor, static_cast<jint>(texture));
		if (local == nullptr || env->ExceptionCheck()) {
			env->ExceptionClear();
			set_error("could not create a SurfaceTexture for the source texture");
			return false;
		}
		surface_texture = static_cast<jobject>(env->NewGlobalRef(local));
		env->DeleteLocalRef(local);
		env->DeleteLocalRef(st_class);
		if (surface_texture == nullptr) {
			set_error("could not keep a reference to the SurfaceTexture");
			return false;
		}

		source_texture.store(texture);
		attach_surface_texture(env);
		return true;
	}

	bool
	init_session()
	{
		XrGraphicsBindingOpenGLESAndroidKHR binding{XR_TYPE_GRAPHICS_BINDING_OPENGL_ES_ANDROID_KHR};
		binding.display = egl_display;
		binding.config = egl_config;
		binding.context = egl_context;

		XrSessionCreateInfo session_info{XR_TYPE_SESSION_CREATE_INFO};
		session_info.next = &binding;
		session_info.systemId = system_id;
		XrResult r = xrCreateSession(instance, &session_info, &session);
		if (XR_FAILED(r)) {
			set_error(std::string("xrCreateSession -> ") + describe_result(r));
			return false;
		}

		// Ask the runtime for the per-eye render size it recommends. CV10 recommends
		// roughly 2240x2240, which is what the panel actually resolves; the previous
		// single 1920x1080 buffer gave each eye less than half of that.
		{
			uint32_t view_config_count = 0;
			if (XR_SUCCEEDED(xrEnumerateViewConfigurations(instance, system_id, 0,
			                                              &view_config_count, nullptr)) &&
			    view_config_count > 0) {
				std::vector<XrViewConfigurationType> configs(view_config_count);
				uint32_t written = 0;
				if (XR_SUCCEEDED(xrEnumerateViewConfigurations(instance, system_id, view_config_count,
				                                              &written, configs.data()))) {
					configs.resize(written);
				}
				const bool has_stereo = std::find(configs.begin(), configs.end(),
				                                  XR_VIEW_CONFIGURATION_TYPE_PRIMARY_STEREO) !=
				                      configs.end();
				if (has_stereo) {
					uint32_t prop_count = 0;
					if (XR_SUCCEEDED(xrEnumerateViewConfigurationViews(
					        instance, system_id, XR_VIEW_CONFIGURATION_TYPE_PRIMARY_STEREO, 0,
					        &prop_count, nullptr)) &&
					    prop_count >= 2) {
						std::vector<XrViewConfigurationView> cfg_views(
						    prop_count, {XR_TYPE_VIEW_CONFIGURATION_VIEW});
						if (XR_SUCCEEDED(xrEnumerateViewConfigurationViews(
						        instance, system_id, XR_VIEW_CONFIGURATION_TYPE_PRIMARY_STEREO,
						        prop_count, &prop_count, cfg_views.data()))) {
							for (int eye = 0; eye < 2 && eye < static_cast<int>(prop_count); ++eye) {
								const uint32_t rw = cfg_views[eye].recommendedImageRectWidth;
								const uint32_t rh = cfg_views[eye].recommendedImageRectHeight;
								recommended_eye_width[eye].store(static_cast<int>(rw));
								recommended_eye_height[eye].store(static_cast<int>(rh));
								LOGI("recommended eye%d %ux%u", eye, rw, rh);
							}
						}
					}
				}
			}
		}

		uint32_t space_count = 0;
		std::vector<XrReferenceSpaceType> spaces;
		if (XR_SUCCEEDED(xrEnumerateReferenceSpaces(session, 0, &space_count, nullptr)) && space_count > 0) {
			spaces.resize(space_count);
			uint32_t written = 0;
			if (XR_SUCCEEDED(xrEnumerateReferenceSpaces(session, space_count, &written, spaces.data()))) {
				spaces.resize(written);
			} else {
				spaces.clear();
			}
		}

		auto supports = [&](XrReferenceSpaceType type) {
			return std::find(spaces.begin(), spaces.end(), type) != spaces.end();
		};

		if (spaces.empty() || supports(XR_REFERENCE_SPACE_TYPE_LOCAL)) {
			reference_space_type = XR_REFERENCE_SPACE_TYPE_LOCAL;
		} else if (supports(XR_REFERENCE_SPACE_TYPE_STAGE)) {
			reference_space_type = XR_REFERENCE_SPACE_TYPE_STAGE;
		} else {
			reference_space_type = XR_REFERENCE_SPACE_TYPE_VIEW;
		}
		LOGI("using reference space type %d", static_cast<int>(reference_space_type));

		XrReferenceSpaceCreateInfo space_info{XR_TYPE_REFERENCE_SPACE_CREATE_INFO};
		space_info.referenceSpaceType = reference_space_type;
		space_info.poseInReferenceSpace.orientation.w = 1.0f;
		r = xrCreateReferenceSpace(session, &space_info, &app_space);
		if (XR_FAILED(r)) {
			set_error(std::string("xrCreateReferenceSpace -> ") + describe_result(r));
			return false;
		}

		// A VIEW space tracks the head; recentering compares the two spaces.
		XrReferenceSpaceCreateInfo view_info{XR_TYPE_REFERENCE_SPACE_CREATE_INFO};
		view_info.referenceSpaceType = XR_REFERENCE_SPACE_TYPE_VIEW;
		view_info.poseInReferenceSpace.orientation.w = 1.0f;
		r = xrCreateReferenceSpace(session, &view_info, &head_space);
		if (XR_FAILED(r)) {
			LOGE("xrCreateReferenceSpace(VIEW) -> %s", describe_result(r).c_str());
			head_space = XR_NULL_HANDLE;
		}
		return true;
	}

	/**
	* Creates the action set the CV10 remotes drive and attaches it to the session.
	*
	* <p>One action can be suggested against several interaction profiles: the runtime
	* then picks whichever profile the hardware on the user's hands actually reports.
	* That is what lets a single set cover the phone-as-controller overlay, a Bluetooth
	* CF20 and a plain Android gamepad at the same time, without the client knowing
	* which one is connected.
	*
	* <p>Every failure here is logged and then ignored. Losing input must degrade to
	* "the panel renders but nothing moves", never to a dead OpenXR session.
	*/
	bool
	init_input()
	{
		auto path_of = [this](const char *literal, XrPath &out) {
			const XrResult rr = xrStringToPath(instance, literal, &out);
			if (XR_FAILED(rr)) {
				LOGI("xrStringToPath(%s) -> %s", literal, describe_result(rr).c_str());
				return false;
			}
			return true;
		};

		XrActionSetCreateInfo set_info{XR_TYPE_ACTION_SET_CREATE_INFO};
		std::strncpy(set_info.actionSetName, "boxscreen_input", XR_MAX_ACTION_SET_NAME_SIZE - 1);
		std::strncpy(set_info.localizedActionSetName, "BoxScreen input",
		XR_MAX_LOCALIZED_ACTION_SET_NAME_SIZE - 1);
		set_info.priority = 0;
		XrResult r = xrCreateActionSet(instance, &set_info, &input_actionset);
		if (XR_FAILED(r)) {
			LOGI("xrCreateActionSet -> %s (input disabled)", describe_result(r).c_str());
			input_actionset = XR_NULL_HANDLE;
			return false;
		}

		// Both hand subaction paths are offered, so one action serves whichever hand
		// the runtime decided the remote belongs to: the phone overlay reports as the
		// left hand, a CF20 as the right.
		path_of("/user/hand/left", hand_paths[0]);
		path_of("/user/hand/right", hand_paths[1]);
		const uint32_t hand_count =
		(hand_paths[0] != XR_NULL_PATH && hand_paths[1] != XR_NULL_PATH) ? 2 : 0;

		auto make_action = [this, hand_count](const char *name, const char *localized,
		XrActionType type, bool per_hand, XrAction &out) {
			XrActionCreateInfo info{XR_TYPE_ACTION_CREATE_INFO};
			std::strncpy(info.actionName, name, XR_MAX_ACTION_NAME_SIZE - 1);
			std::strncpy(info.localizedActionName, localized, XR_MAX_LOCALIZED_ACTION_NAME_SIZE - 1);
			info.actionType = type;
			info.countSubactionPaths = per_hand ? hand_count : 0;
			info.subactionPaths = per_hand ? hand_paths : nullptr;
			const XrResult rr = xrCreateAction(input_actionset, &info, &out);
			if (XR_FAILED(rr)) {
				LOGI("xrCreateAction(%s) -> %s", name, describe_result(rr).c_str());
				out = XR_NULL_HANDLE;
				return false;
			}
			return true;
		};

		bool ok = true;
		ok &= make_action("trackpad", "Trackpad", XR_ACTION_TYPE_VECTOR2F_INPUT, true, act_trackpad);
		ok &= make_action("trackpad_touch", "Trackpad touch", XR_ACTION_TYPE_BOOLEAN_INPUT, true,
		act_trackpad_touch);
		ok &= make_action("trackpad_click", "Trackpad click", XR_ACTION_TYPE_BOOLEAN_INPUT, true,
		act_trackpad_click);
		ok &= make_action("aim", "Aim", XR_ACTION_TYPE_POSE_INPUT, true, act_aim);
		ok &= make_action("back", "Back", XR_ACTION_TYPE_BOOLEAN_INPUT, true, act_back);
		ok &= make_action("menu", "Menu", XR_ACTION_TYPE_BOOLEAN_INPUT, true, act_menu);
		// The gamepad has no hand subaction path, so its actions must be created
		// without one: an action carrying subaction paths only answers for those.
		ok &= make_action("stick", "Stick", XR_ACTION_TYPE_VECTOR2F_INPUT, false, act_stick);
		ok &= make_action("click", "Click", XR_ACTION_TYPE_BOOLEAN_INPUT, false, act_click);
		if (!ok) {
			return false;
		}

		// One aim space per hand: the phone overlay reports as the left hand and a
		// CF20 as the right, so the pointer must work for whichever is in use.
		for (int hand = 0; hand < 2; ++hand) {
			if (act_aim == XR_NULL_HANDLE || hand_paths[hand] == XR_NULL_PATH) {
				continue;
			}
			XrActionSpaceCreateInfo space_info{XR_TYPE_ACTION_SPACE_CREATE_INFO};
			space_info.action = act_aim;
			space_info.subactionPath = hand_paths[hand];
			space_info.poseInActionSpace.orientation.w = 1.0f;
			const XrResult rr = xrCreateActionSpace(session, &space_info, &aim_space[hand]);
			if (XR_FAILED(rr)) {
				LOGI("xrCreateActionSpace(aim %s) -> %s", hand == 0 ? "left" : "right",
				     describe_result(rr).c_str());
				aim_space[hand] = XR_NULL_HANDLE;
			}
		}

		auto suggest = [this](const char *profile, const std::vector<std::pair<std::string, XrAction>> &list) {
			XrPath profile_path = XR_NULL_PATH;
			if (XR_FAILED(xrStringToPath(instance, profile, &profile_path))) {
				LOGI("skip profile %s (no path)", profile);
				return;
			}
			std::vector<XrActionSuggestedBinding> bindings;
			bindings.reserve(list.size());
			for (const auto &entry : list) {
				XrPath p = XR_NULL_PATH;
				if (entry.second == XR_NULL_HANDLE ||
				    XR_FAILED(xrStringToPath(instance, entry.first.c_str(), &p))) {
					LOGI("  skip %s (no such path)", entry.first.c_str());
					continue;
				}
				bindings.push_back({entry.second, p});
			}
			if (bindings.empty()) {
				return;
			}
			XrInteractionProfileSuggestedBinding suggested{
			    XR_TYPE_INTERACTION_PROFILE_SUGGESTED_BINDING};
			suggested.interactionProfile = profile_path;
			suggested.countSuggestedBindings = static_cast<uint32_t>(bindings.size());
			suggested.suggestedBindings = bindings.data();
			const XrResult rr = xrSuggestInteractionProfileBindings(instance, &suggested);
			LOGI("suggested %zu bindings for %s -> %s", bindings.size(), profile,
			     describe_result(rr).c_str());
			if (XR_FAILED(rr)) {
				// A rejected profile means one bad subaction path. Retry one at a time
				// so the log names the offender instead of the whole set.
				for (const XrActionSuggestedBinding &single : bindings) {
					XrInteractionProfileSuggestedBinding one{
					    XR_TYPE_INTERACTION_PROFILE_SUGGESTED_BINDING};
					one.interactionProfile = profile_path;
					one.countSuggestedBindings = 1;
					one.suggestedBindings = &single;
					char buf[XR_MAX_PATH_LENGTH] = {0};
					uint32_t len = 0;
					xrPathToString(instance, single.binding, sizeof(buf), &len, buf);
					const XrResult ra = xrSuggestInteractionProfileBindings(instance, &one);
					if (XR_FAILED(ra)) {
						LOGI("  rejected: %s -> %s", buf, describe_result(ra).c_str());
					}
				}
			}
		};

		// Primary path: a CV10 remote resolves to khr/simple_controller. Profile
		// resolution tries the device's native profile, then huawei, then *simple*
		// before any compatibility rebinding, and simple is the only one activated for
		// a phone pad or a CF20. It carries aim pose plus select/menu and no trackpad,
		// so the pointer comes from the aim ray rather than a panel coordinate.
		for (int hand = 0; hand < 2; ++hand) {
			if (hand_paths[hand] == XR_NULL_PATH) {
				continue;
			}
			const std::string p =
			    std::string(hand == 0 ? "/user/hand/left/input/" : "/user/hand/right/input/");
			suggest("/interaction_profiles/khr/simple_controller",
			        {{p + "aim/pose", act_aim},
			         {p + "select/click", act_click},
			         {p + "menu/click", act_menu}});
		}
		// Rich fallback: if the full huawei profile is ever activated the trackpad
		// exists and beats the aim ray on precision.
		for (int hand = 0; hand < 2; ++hand) {
			if (hand_paths[hand] == XR_NULL_PATH) {
				continue;
			}
			const std::string p =
			    std::string(hand == 0 ? "/user/hand/left/input/" : "/user/hand/right/input/");
			suggest("/interaction_profiles/huawei/controller",
			        {{p + "trackpad", act_trackpad},
			         {p + "trackpad/touch", act_trackpad_touch},
			         {p + "trackpad/click", act_trackpad_click},
			         {p + "aim/pose", act_aim},
			         {p + "back/click", act_back},
			         {p + "home/click", act_menu}});
		}
		// A plain Android gamepad. The profile calls its back button view; there is
		// no /user/gamepad/input/back.
		suggest("/interaction_profiles/microsoft/xbox_controller",
		        {{"/user/gamepad/input/thumbstick_left", act_stick},
		         {"/user/gamepad/input/a/click", act_click},
		         {"/user/gamepad/input/view/click", act_back},
		         {"/user/gamepad/input/menu/click", act_menu}});

		XrSessionActionSetsAttachInfo attach{XR_TYPE_SESSION_ACTION_SETS_ATTACH_INFO};
		attach.countActionSets = 1;
		attach.actionSets = &input_actionset;
		r = xrAttachSessionActionSets(session, &attach);
		if (XR_FAILED(r)) {
			LOGI("xrAttachSessionActionSets -> %s (input disabled)", describe_result(r).c_str());
			return false;
		}
		LOGI("input ready: action set attached");
		return true;
	}

	/**
	 * Rotates the aim direction so the direction captured as "centre" points down -Z.
	 *
	 * <p>Only the difference from the captured reference reaches the intersection, so
	 * a constant pitch or yaw bias in the remote cancels out instead of pinning the
	 * pointer to an edge.
	 */
	XrVector3f
	apply_aim_bias(const XrVector3f &forward) const
	{
		// q = reference * conjugate(forward) applied to forward's own frame: build the
		// quaternion that rotates the reference onto -Z, then apply it to forward.
		const XrVector3f target{0.0f, 0.0f, -1.0f};
		const XrQuaternionf to_centre = quat_between(aim_reference, target);
		return quat_rotate(to_centre, forward);
	}

	/** Shortest-arc quaternion rotating @p from onto @p to (both unit length). */
	static XrQuaternionf
	quat_between(const XrVector3f &from, const XrVector3f &to)
	{
		const float dot = from.x * to.x + from.y * to.y + from.z * to.z;
		if (dot > 0.9999f) {
			return {0.0f, 0.0f, 0.0f, 1.0f};
		}
		if (dot < -0.9999f) {
			// Opposite vectors: any perpendicular axis is a valid 180 degree rotation.
			return {0.0f, 1.0f, 0.0f, 0.0f};
		}
		XrVector3f axis{from.y * to.z - from.z * to.y, from.z * to.x - from.x * to.z,
		                from.x * to.y - from.y * to.x};
		const float len = std::sqrt(axis.x * axis.x + axis.y * axis.y + axis.z * axis.z);
		if (len < 1e-6f) {
			return {0.0f, 0.0f, 0.0f, 1.0f};
		}
		axis.x /= len;
		axis.y /= len;
		axis.z /= len;
		const float angle = std::acos(std::clamp(dot, -1.0f, 1.0f));
		const float s = std::sin(angle * 0.5f);
		return {axis.x * s, axis.y * s, axis.z * s, std::cos(angle * 0.5f)};
	}

	/**
	 * Intersects the aim ray with the panel plane and returns panel-normalised UV.
	 *
	 * <p>The ray arrives in app space, which is also where the panel is placed, so this
	 * is a plane intersection rather than any projection maths. A wearer aiming outside
	 * the panel still gets a clamped edge coordinate.
	 */
	bool
	aim_hit_panel(XrTime display_time, float &u, float &v)
	{
		if (app_space == XR_NULL_HANDLE) {
			return false;
		}
		// CV10 is a 3DoF headset: only the orientation is tracked. The panel is placed
		// in app space, and app space is re-anchored on the head by apply_recenter(),
		// so the eye always sits at the app-space origin. The aim ray therefore has to
		// start there too, or the ray and the panel are measured from different points.
		//
		// The position the runtime does report must NOT be used. MONADO synthesises it
		// with an arm model (cv10_pose_models.c: cv10_arm_model_apply) -- a wrist about
		// 0.75 m below the head plus a 0.65 m forearm, landing near (0.22, -0.75, -0.39)
		// for a level aim. Starting the ray there points it back up at the panel from a
		// metre below, so the hit lands past the bottom edge and the pointer pins to
		// v = 1.000 on every frame while u still drifts. (Measured on the device before
		// this fix: 3024/3024 samples at v = 1.000.)
		//
		// Try each hand: whichever remote is held reports a valid aim pose.
		XrSpaceLocation location{XR_TYPE_SPACE_LOCATION};
		bool have_aim = false;
		for (int hand = 0; hand < 2 && !have_aim; ++hand) {
			if (aim_space[hand] == XR_NULL_HANDLE) {
				continue;
			}
			XrSpaceLocation candidate{XR_TYPE_SPACE_LOCATION};
			if (XR_FAILED(xrLocateSpace(aim_space[hand], app_space, display_time, &candidate))) {
				continue;
			}
			if ((candidate.locationFlags & XR_SPACE_LOCATION_ORIENTATION_VALID_BIT) == 0) {
				continue;
			}
			location = candidate;
			have_aim = true;
		}
		if (!have_aim) {
			return false;
		}

		XrPosef panel_pose{};
		XrExtent2Df panel_size{};
		panel_geometry(panel_pose, panel_size);
		if (panel_size.width <= 0.0f || panel_size.height <= 0.0f) {
			return false;
		}

		// The aim space points down -Z, matching the quad layer's convention. The ray
		// starts at the eye (app-space origin), never at the posed wrist -- see above.
		const XrVector3f origin = {0.0f, 0.0f, 0.0f};
		XrVector3f forward = quat_rotate(location.pose.orientation, {0.0f, 0.0f, -1.0f});

		// A CV10 remote reports a constant pitch bias: holding it naturally points the
		// aim ray a dozen degrees above where the wearer is looking, which is about the
		// full half-height of the panel. An absolute intersection would pin the pointer
		// to the top edge no matter where the remote is pointed.
		//
		// So the panel is addressed by aim *movement* rather than by absolute aim: the
		// direction observed when the panel appeared is treated as "centre", and only
		// what the wearer does relative to that moves the cursor. This is how a 3DoF
		// pointer is normally built, and it removes any constant bias on both axes.
		if (!aim_reference_valid) {
			aim_reference = forward;
			aim_reference_valid = true;
		}
		forward = apply_aim_bias(forward);
		// Work in panel-local space so the panel plane is simply z == 0.
		const XrVector3f to_origin{origin.x - panel_pose.position.x, origin.y - panel_pose.position.y,
		                           origin.z - panel_pose.position.z};
		const XrQuaternionf inverse{panel_pose.orientation.x * -1.0f, panel_pose.orientation.y * -1.0f,
		                            panel_pose.orientation.z * -1.0f, panel_pose.orientation.w};
		const XrVector3f local_origin = quat_rotate(inverse, to_origin);
		const XrVector3f local_dir = quat_rotate(inverse, forward);
		if (std::fabs(local_dir.z) < 1e-5f) {
			return false;
		}
		const float t = -local_origin.z / local_dir.z;
		if (t <= 0.0f) {
			return false;
		}
		u = clamp01((local_origin.x + local_dir.x * t) / panel_size.width + 0.5f);
		// Panel-local +Y points up while panel V grows downwards.
		v = clamp01(0.5f - (local_origin.y + local_dir.y * t) / panel_size.height);
		return true;
	}


	/** Diagnostic: 0 = no aim pose at all, 1 = only orientation, 2 = full pose. */
	int
	aim_pose_state(XrTime display_time)
	{
		if (app_space == XR_NULL_HANDLE) {
			return 0;
		}
		for (int hand = 0; hand < 2; ++hand) {
			if (aim_space[hand] == XR_NULL_HANDLE) {
				continue;
			}
			XrSpaceLocation loc{XR_TYPE_SPACE_LOCATION};
			if (XR_FAILED(xrLocateSpace(aim_space[hand], app_space, display_time, &loc))) {
				continue;
			}
			if ((loc.locationFlags & XR_SPACE_LOCATION_ORIENTATION_VALID_BIT) == 0) {
				continue;
			}
			const bool pos = (loc.locationFlags & XR_SPACE_LOCATION_POSITION_VALID_BIT) != 0;
			return pos ? 2 : 1;
		}
		return 0;
	}

	/** Diagnostic: the aim direction in app space, or a zero vector if none. */
XrVector3f
aim_direction(XrTime display_time)
{
for (int hand = 0; hand < 2; ++hand) {
if (aim_space[hand] == XR_NULL_HANDLE) {
continue;
}
XrSpaceLocation loc{XR_TYPE_SPACE_LOCATION};
if (XR_FAILED(xrLocateSpace(aim_space[hand], app_space, display_time, &loc)) ||
    (loc.locationFlags & XR_SPACE_LOCATION_ORIENTATION_VALID_BIT) == 0) {
continue;
}
return quat_rotate(loc.pose.orientation, {0.0f, 0.0f, -1.0f});
}
return {0.0f, 0.0f, 0.0f};
}

/** Diagnostic: which hand supplied the pose, or -1. */
	int
	aim_hand(XrTime display_time)
	{
		for (int hand = 0; hand < 2; ++hand) {
			if (aim_space[hand] == XR_NULL_HANDLE) {
				continue;
			}
			XrSpaceLocation loc{XR_TYPE_SPACE_LOCATION};
			if (XR_SUCCEEDED(xrLocateSpace(aim_space[hand], app_space, display_time, &loc)) &&
			    (loc.locationFlags & XR_SPACE_LOCATION_ORIENTATION_VALID_BIT) != 0) {
				return hand;
			}
		}
		return -1;
	}


	/**
	* Samples the action set once per frame and publishes a pointer position.
	*
	* <p>Preference order follows precision: an absolute trackpad position is exact,
	* a gamepad stick is integrated, and with neither the pointer simply stays put.
	* The runtime reports VECTOR2F inputs in -1..1, so the mapping to the 0..1 panel
	* coordinate is (value + 1) / 2.
	*/
	void
	poll_input(XrTime display_time)
	{
		if (input_actionset == XR_NULL_HANDLE || session == XR_NULL_HANDLE) {
			return;
		}
		XrActiveActionSet active{input_actionset, XR_NULL_PATH};
		XrActionsSyncInfo sync{XR_TYPE_ACTIONS_SYNC_INFO};
		sync.countActiveActionSets = 1;
		sync.activeActionSets = &active;
		if (XR_FAILED(xrSyncActions(session, &sync))) {
			return;
		}

		// Primary path: the aim ray. A CV10 remote resolves to khr/simple_controller,
		// which carries a pose but no trackpad, so the panel coordinate comes from
		// intersecting the aim ray with the plane the wearer is looking at.
		bool visible = false;
		float u = pointer_u;
		float v = pointer_v;
		{
			float hit_u = 0.0f;
			float hit_v = 0.0f;
			if (aim_hit_panel(display_time, hit_u, hit_v)) {
				u = hit_u;
				v = hit_v;
				visible = true;
			}
		}
		const bool aim_visible = visible;
		// One line per second: separates "no pose arrives" from "the aim misses the
		// panel", which are otherwise indistinguishable from a dead pointer.
		{
			static int64_t last_log = 0;
			const int64_t now = now_ns();
			if (now - last_log >= 1000000000LL) {
				last_log = now;
				LOGI("pointer: aim=%d u=%.3f v=%.3f pose=%d hand=%d dir=(%.2f %.2f %.2f)",
				     aim_visible ? 1 : 0, u, v, aim_pose_state(display_time),
				     aim_hand(display_time), aim_direction(display_time).x,
				     aim_direction(display_time).y, aim_direction(display_time).z);
			}
		}
		// Fallback 1: an absolute trackpad position, for profiles that report one.
		// The aim ray wins on precision, so this only fills in when no pose arrived.
		for (uint32_t i = 0; !aim_visible && i < hand_count(); ++i) {
			XrActionStateVector2f state{XR_TYPE_ACTION_STATE_VECTOR2F};
			XrActionStateGetInfo info{XR_TYPE_ACTION_STATE_GET_INFO};
			info.action = act_trackpad;
			info.subactionPath = hand_paths[i];
			if (act_trackpad == XR_NULL_HANDLE || XR_FAILED(xrGetActionStateVector2f(session, &info, &state)) ||
			!state.isActive) {
				continue;
			}
			XrActionStateBoolean touch{XR_TYPE_ACTION_STATE_BOOLEAN};
			XrActionStateGetInfo touch_info{XR_TYPE_ACTION_STATE_GET_INFO};
			touch_info.action = act_trackpad_touch;
			touch_info.subactionPath = hand_paths[i];
			bool touched = true;
			if (act_trackpad_touch != XR_NULL_HANDLE &&
			XR_SUCCEEDED(xrGetActionStateBoolean(session, &touch_info, &touch))) {
				touched = touch.currentState;
			}
			if (!touched) {
				continue;
			}
			u = clamp01((state.currentState.x + 1.0f) * 0.5f);
			v = clamp01((state.currentState.y + 1.0f) * 0.5f);
			visible = true;
			break;
		}

		// 2. Gamepad stick, integrated over the frame delta.
		if (!visible && act_stick != XR_NULL_HANDLE) {
			XrActionStateVector2f stick{XR_TYPE_ACTION_STATE_VECTOR2F};
			XrActionStateGetInfo info{XR_TYPE_ACTION_STATE_GET_INFO};
			info.action = act_stick;
			info.subactionPath = XR_NULL_PATH;
			if (XR_SUCCEEDED(xrGetActionStateVector2f(session, &info, &stick)) && stick.isActive) {
				const float x = stick.currentState.x;
				const float y = stick.currentState.y;
				if (std::fabs(x) > 0.12f || std::fabs(y) > 0.12f) {
					const int64_t now = now_ns();
					const float dt = last_stick_ns == 0
					? 1.0f / 60.0f
					: std::min(0.1f, static_cast<float>(now - last_stick_ns) * 1e-9f);
					last_stick_ns = now;
					// A full deflection crosses the panel in about 1.2 s.
					u = clamp01(pointer_u + x * dt * 0.85f);
					v = clamp01(pointer_v - y * dt * 0.85f);
					visible = true;
				} else {
					last_stick_ns = 0;
				}
			}
		} else {
			last_stick_ns = 0;
		}

		// 3. Edge-detect the buttons so Java sees one press per activation.
		bool click = false;
		bool back = false;
		bool menu = false;
		auto boolean_state = [this](XrAction action, XrPath sub, bool &out) {
			if (action == XR_NULL_HANDLE) {
				return;
			}
			XrActionStateBoolean state{XR_TYPE_ACTION_STATE_BOOLEAN};
			XrActionStateGetInfo info{XR_TYPE_ACTION_STATE_GET_INFO};
			info.action = action;
			info.subactionPath = sub;
			if (XR_SUCCEEDED(xrGetActionStateBoolean(session, &info, &state)) && state.isActive) {
				out = state.currentState;
			}
		};
		bool click_level = false;
		for (uint32_t i = 0; i < hand_count(); ++i) {
			bool pad = false;
			boolean_state(act_trackpad_click, hand_paths[i], pad);
			click_level = click_level || pad;
			bool b = false;
			boolean_state(act_back, hand_paths[i], b);
			back = back || b;
			bool m = false;
			boolean_state(act_menu, hand_paths[i], m);
			menu = menu || m;
		}
		bool pad_click = false;
		boolean_state(act_click, XR_NULL_PATH, pad_click);
		click_level = click_level || pad_click;
		click = click_level && !last_click;
		last_click = click_level;

		{
			std::lock_guard<std::mutex> lock(pointer_mutex);
			pointer_u = u;
			pointer_v = v;
			// Visibility is a level, not a latch. Latching it meant the Java side could
			// never learn that the aim was lost, so it kept drawing a pointer from the
			// last known u/v forever -- a stale cursor looked exactly like a frozen one.
			// A button press still shows the cursor even with no aim, so a click is
			// never silently swallowed.
			pointer_visible = visible || click || back || menu;
			pointer_click = click;
			pointer_back = back;
			pointer_menu = menu;
		}
		(void)display_time;
	}

	bool
	init_swapchain()
	{
		uint32_t format_count = 0;
		XrResult r = xrEnumerateSwapchainFormats(session, 0, &format_count, nullptr);
		if (XR_FAILED(r)) {
			set_error(std::string("xrEnumerateSwapchainFormats -> ") + describe_result(r));
			return false;
		}
		std::vector<int64_t> formats(format_count);
		if (format_count > 0) {
			r = xrEnumerateSwapchainFormats(session, format_count, &format_count, formats.data());
			if (XR_FAILED(r)) {
				set_error(std::string("xrEnumerateSwapchainFormats(2) -> ") + describe_result(r));
				return false;
			}
		}

		int64_t chosen = 0;
		for (int64_t f : formats) {
			if (f == GL_SRGB8_ALPHA8) {
				chosen = f;
				break;
			}
		}
		if (chosen == 0) {
			for (int64_t f : formats) {
				if (f == GL_RGBA8) {
					chosen = f;
					break;
				}
			}
		}
		if (chosen == 0) {
			set_error("the runtime exposes no RGBA GLES swapchain format");
			return false;
		}

		// One quad layer carries the whole desktop for both eyes: the runtime places it
		// and projects it per eye, so this client never builds a view or projection
		// matrix. That is what PiliPlus and the earlier working BoxScreen build did.
		//
		// The buffer is exactly the virtual display size. It used to be scaled 2x here,
		// which was pure waste: the source texture is whatever the virtual display
		// rendered, so blowing the output up added no information and only pushed the
		// buffer against the Vulkan surface limit (4096x4096). Sharpness comes from
		// rendering the desktop larger in the first place, which the Java side now does.
		int width = requested_width.load();
		int height = requested_height.load();
		if (width <= 0 || height <= 0) {
			width = 1920;
			height = 1080;
		}

		// Clamp, then restore the aspect from the shrunken axis so the panel is never
		// stretched by the runtime's maximum swapchain size.
		const int max_w = max_swapchain_width.load();
		const int max_h = max_swapchain_height.load();
		const float aspect = static_cast<float>(width) / static_cast<float>(height);
		if (max_w > 0 && width > max_w) {
			width = max_w;
			height = static_cast<int>(width / aspect);
		}
		if (max_h > 0 && height > max_h) {
			height = max_h;
			width = static_cast<int>(height * aspect);
		}

		XrSwapchainCreateInfo sci{XR_TYPE_SWAPCHAIN_CREATE_INFO};
		sci.usageFlags = XR_SWAPCHAIN_USAGE_SAMPLED_BIT | XR_SWAPCHAIN_USAGE_COLOR_ATTACHMENT_BIT;
		sci.format = chosen;
		sci.sampleCount = 1;
		sci.width = static_cast<uint32_t>(width);
		sci.height = static_cast<uint32_t>(height);
		sci.faceCount = 1;
		sci.arraySize = 1;
		sci.mipCount = 1;
		r = xrCreateSwapchain(session, &sci, &quad_swapchain);
		if (XR_FAILED(r)) {
			set_error(std::string("xrCreateSwapchain(quad) -> ") + describe_result(r));
			return false;
		}

		uint32_t image_count = 0;
		r = xrEnumerateSwapchainImages(quad_swapchain, 0, &image_count, nullptr);
		if (XR_FAILED(r) || image_count == 0 || image_count > kMaxSwapchainImages) {
			set_error("unexpected swapchain image count");
			return false;
		}
		std::vector<XrSwapchainImageOpenGLESKHR> images(image_count,
		                                               {XR_TYPE_SWAPCHAIN_IMAGE_OPENGL_ES_KHR});
		r = xrEnumerateSwapchainImages(quad_swapchain, image_count, &image_count,
		                               reinterpret_cast<XrSwapchainImageBaseHeader *>(images.data()));
		if (XR_FAILED(r)) {
			set_error(std::string("xrEnumerateSwapchainImages -> ") + describe_result(r));
			return false;
		}
		quad_textures.clear();
		for (uint32_t i = 0; i < image_count; ++i) {
			quad_textures.push_back(images[i].image);
		}
		quad_width.store(width);
		quad_height.store(height);
		LOGI("swapchain quad %dx%d format=0x%llx images=%u", width, height,
		     static_cast<long long>(chosen), image_count);
		return true;
	}

	bool
	init_gl()
	{
		GLuint vs = compile_shader(GL_VERTEX_SHADER, kVertexShader, "vertex shader");
		if (vs == 0) {
			return false;
		}
		GLuint fs = compile_shader(GL_FRAGMENT_SHADER, kFragmentShader, "fragment shader");
		if (fs == 0) {
			glDeleteShader(vs);
			return false;
		}
		program = glCreateProgram();
		glAttachShader(program, vs);
		glAttachShader(program, fs);
		glBindAttribLocation(program, 0, "aPos");
		glBindAttribLocation(program, 1, "aUv");
		glLinkProgram(program);
		glDeleteShader(vs);
		glDeleteShader(fs);
		GLint linked = 0;
		glGetProgramiv(program, GL_LINK_STATUS, &linked);
		if (!linked) {
			char log[1024] = {};
			glGetProgramInfoLog(program, sizeof(log) - 1, nullptr, log);
			set_error(std::string("program link failed: ") + log);
			return false;
		}
		uniform_texture = glGetUniformLocation(program, "uTex");
		uniform_tex_matrix = glGetUniformLocation(program, "uTexMatrix");

		glGenVertexArrays(1, &vao);
		glBindVertexArray(vao);
		glGenBuffers(1, &vbo);
		glBindBuffer(GL_ARRAY_BUFFER, vbo);
		const GLfloat quad[] = {
		    -1.0f, -1.0f, 0.0f, 0.0f,
		    1.0f,  -1.0f, 1.0f, 0.0f,
		    -1.0f, 1.0f,  0.0f, 1.0f,
		    1.0f,  1.0f,  1.0f, 1.0f,
		};
		glBufferData(GL_ARRAY_BUFFER, sizeof(quad), quad, GL_STATIC_DRAW);
		glEnableVertexAttribArray(0);
		glVertexAttribPointer(0, 2, GL_FLOAT, GL_FALSE, 4 * sizeof(GLfloat), nullptr);
		glEnableVertexAttribArray(1);
		glVertexAttribPointer(1, 2, GL_FLOAT, GL_FALSE, 4 * sizeof(GLfloat),
		                      reinterpret_cast<const void *>(2 * sizeof(GLfloat)));
		glBindVertexArray(0);

		glGenFramebuffers(1, &fbo);
		return true;
	}

	void
	render_loop(JNIEnv *env)
	{
		stats_start_ns.store(now_ns());
		bool session_running = false;

		while (running.load()) {
			XrEventDataBuffer event{XR_TYPE_EVENT_DATA_BUFFER};
			while (xrPollEvent(instance, &event) == XR_SUCCESS) {
				if (event.type == XR_TYPE_EVENT_DATA_SESSION_STATE_CHANGED) {
					auto *changed = reinterpret_cast<XrEventDataSessionStateChanged *>(&event);
					session_state.store(changed->state);
					LOGI("session state -> %s", session_state_name(changed->state));
					handle_state(changed->state, session_running);
				} else if (event.type == XR_TYPE_EVENT_DATA_INSTANCE_LOSS_PENDING) {
					LOGE("the runtime reported an instance loss");
					running.store(false);
				} else if (event.type == XR_TYPE_EVENT_DATA_REFERENCE_SPACE_CHANGE_PENDING) {
					LOGI("reference space change pending");
				}
				event = XrEventDataBuffer{XR_TYPE_EVENT_DATA_BUFFER};
			}

			if (!session_running) {
				std::this_thread::sleep_for(std::chrono::milliseconds(10));
				continue;
			}

			XrFrameWaitInfo wait_info{XR_TYPE_FRAME_WAIT_INFO};
			XrFrameState frame_state{XR_TYPE_FRAME_STATE};
			XrResult r = xrWaitFrame(session, &wait_info, &frame_state);
			if (XR_FAILED(r)) {
				LOGE("xrWaitFrame -> %s", describe_result(r).c_str());
				break;
			}
			XrFrameBeginInfo begin_info{XR_TYPE_FRAME_BEGIN_INFO};
			r = xrBeginFrame(session, &begin_info);
			if (XR_FAILED(r)) {
				LOGE("xrBeginFrame -> %s", describe_result(r).c_str());
				break;
			}

			if (recenter_requested.exchange(false)) {
				apply_recenter(frame_state.predictedDisplayTime);
			}

			// Sample the remotes after the frame time is known so stick integration
			// has a real delta, and before the layer is built so the pointer Java
			// draws this frame matches the pose used this frame.
			poll_input(frame_state.predictedDisplayTime);

			bool rendered = false;
			XrCompositionLayerQuad quad{XR_TYPE_COMPOSITION_LAYER_QUAD};

			if (frame_state.shouldRender) {
				rendered = render_quad_frame(env, quad);
			}

			const XrCompositionLayerBaseHeader *layers[1] = {nullptr};
			XrFrameEndInfo end_info{XR_TYPE_FRAME_END_INFO};
			end_info.displayTime = frame_state.predictedDisplayTime;
			end_info.environmentBlendMode = XR_ENVIRONMENT_BLEND_MODE_OPAQUE;
			end_info.layerCount = 0;
			end_info.layers = layers;
			if (rendered) {
				layers[0] = reinterpret_cast<const XrCompositionLayerBaseHeader *>(&quad);
				end_info.layerCount = 1;
			}

			r = xrEndFrame(session, &end_info);
			if (XR_FAILED(r)) {
				LOGE("xrEndFrame -> %s", describe_result(r).c_str());
			} else if (rendered) {
				frames_rendered.fetch_add(1);
			}

			// Frame-loop health. Without this a silent stall looks identical to a
			// black screen with no error, which is exactly how the empty-desktop bug
			// presented itself.
			const int64_t now_frame_ns = now_ns();
			int64_t last_frame_ns = last_frame_log_ns.load();
			if (now_frame_ns - last_frame_ns > 1000000000LL) {
				if (last_frame_log_ns.compare_exchange_strong(last_frame_ns, now_frame_ns)) {
					LOGI("frame loop: shouldRender=%d rendered=%d layers=%u total=%lld endFrame=%s",
					     frame_state.shouldRender ? 1 : 0, rendered ? 1 : 0,
					     static_cast<unsigned>(end_info.layerCount),
					     frames_rendered.load(), describe_result(r).c_str());
				}
			}
		}

		if (session_running) {
			xrEndSession(session);
		}
	}

	void
	handle_state(XrSessionState state, bool &session_running)
	{
		switch (state) {
		case XR_SESSION_STATE_READY: {
			XrSessionBeginInfo begin{XR_TYPE_SESSION_BEGIN_INFO};
			begin.primaryViewConfigurationType = XR_VIEW_CONFIGURATION_TYPE_PRIMARY_STEREO;
			const XrResult r = xrBeginSession(session, &begin);
			if (XR_SUCCEEDED(r)) {
				session_running = true;
				LOGI("session begun");
			} else {
				LOGE("xrBeginSession -> %s", describe_result(r).c_str());
			}
			break;
		}
		case XR_SESSION_STATE_STOPPING:
			session_running = false;
			xrEndSession(session);
			LOGI("session ended");
			break;
		case XR_SESSION_STATE_EXITING:
		case XR_SESSION_STATE_LOSS_PENDING:
			session_running = false;
			running.store(false);
			break;
		default:
			break;
		}
	}

	/**
	 * Fills the single quad swapchain with the desktop texture.
	 *
	 * <p>The quad layer does the placing: the runtime receives a pose, a size in metres
	 * and one texture, then projects it for each eye with the headset's own optics. This
	 * client therefore never builds a view or projection matrix -- the fault that made
	 * the projection path render a black panel cannot occur here.
	 */
	bool
	render_quad_frame(JNIEnv *env, XrCompositionLayerQuad &quad)
	{
		uint32_t image_index = 0;
		XrSwapchainImageAcquireInfo acquire{XR_TYPE_SWAPCHAIN_IMAGE_ACQUIRE_INFO};
		if (XR_FAILED(xrAcquireSwapchainImage(quad_swapchain, &acquire, &image_index))) {
			return false;
		}
		XrSwapchainImageWaitInfo wait_image{XR_TYPE_SWAPCHAIN_IMAGE_WAIT_INFO};
		wait_image.timeout = XR_INFINITE_DURATION;
		// Acquired, so the caller releases it on every path below.
		if (XR_FAILED(xrWaitSwapchainImage(quad_swapchain, &wait_image))) {
			release_quad_image();
			return false;
		}
		if (image_index >= quad_textures.size()) {
			release_quad_image();
			return false;
		}

		const int w = quad_width.load();
		const int h = quad_height.load();

		float transform[16] = {1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1};
		const bool have_source = pull_source_frame(env, transform);
		log_source_health(have_source, transform);

		glBindFramebuffer(GL_FRAMEBUFFER, fbo);
		glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D,
		                       quad_textures[image_index], 0);
		if (glCheckFramebufferStatus(GL_FRAMEBUFFER) != GL_FRAMEBUFFER_COMPLETE) {
			LOGE("the quad swapchain image is not framebuffer complete");
			glBindFramebuffer(GL_FRAMEBUFFER, 0);
			release_quad_image();
			return false;
		}

		glViewport(0, 0, w, h);
		glClearColor(0.0f, 0.0f, 0.0f, 1.0f);
		glClear(GL_COLOR_BUFFER_BIT);

		if (have_source) {
			glUseProgram(program);
			glActiveTexture(GL_TEXTURE0);
			glBindTexture(GL_TEXTURE_EXTERNAL_OES, source_texture.load());
			glUniform1i(uniform_texture, 0);
			glUniformMatrix4fv(uniform_tex_matrix, 1, GL_FALSE, transform);
			glBindVertexArray(vao);
			glDrawArrays(GL_TRIANGLE_STRIP, 0, 4);
			glBindVertexArray(0);
			glBindTexture(GL_TEXTURE_EXTERNAL_OES, 0);
		}

		glBindFramebuffer(GL_FRAMEBUFFER, 0);
		glFinish();

		build_quad_layer(quad);
		release_quad_image();
		return true;
	}

	void
	release_quad_image()
	{
		XrSwapchainImageReleaseInfo release{XR_TYPE_SWAPCHAIN_IMAGE_RELEASE_INFO};
		xrReleaseSwapchainImage(quad_swapchain, &release);
	}

	/** Places the panel in app space and hands the texture to the runtime. */
	/**
	 * Panel pose and size in app space.
	 *
	 * <p>Single source of truth: the composition layer places the panel with these
	 * values and the aim-ray hit test intersects the same plane, so the pointer can
	 * never drift away from what the wearer sees.
	 */
	void
	panel_geometry(XrPosef &pose, XrExtent2Df &size) const
	{
		pose = XrPosef{};
		const float yaw = screen_yaw_deg.load() * 3.14159265358979f / 180.0f;
		if (std::fabs(yaw) > 1e-4f) {
			pose.orientation.y = std::sin(yaw * 0.5f);
			pose.orientation.w = std::cos(yaw * 0.5f);
		} else {
			pose.orientation.w = 1.0f;
		}
		pose.position.z = -screen_distance_m.load();
		// Drop the centre slightly below the eye line: reading comfort peaks when the
		// top quarter of the panel sits at or just under eye height.
		pose.position.y = kVerticalOffsetM;
		size.width = screen_width_m.load();
		size.height = screen_height_m.load();
	}


	void
	build_quad_layer(XrCompositionLayerQuad &quad) const
	{
		XrPosef pose{};
		XrExtent2Df size{};
		panel_geometry(pose, size);

		quad.layerFlags = 0;
		quad.space = app_space;
		quad.eyeVisibility = XR_EYE_VISIBILITY_BOTH;
		quad.subImage.swapchain = quad_swapchain;
		quad.subImage.imageRect.offset = {0, 0};
		quad.subImage.imageRect.extent = {quad_width.load(), quad_height.load()};
		quad.subImage.imageArrayIndex = 0;
		quad.pose = pose;
		quad.size = size;
	}

	/** One line per second on whether the desktop texture arrived. */
	void
	log_source_health(bool have_source, const float transform[16])
	{
		static int64_t last_log_ns = 0;
		static int ok_count = 0;
		static int bad_count = 0;
		if (have_source) {
			++ok_count;
		} else {
			++bad_count;
		}
		const int64_t now = now_ns();
		if (now - last_log_ns >= 1000000000LL) {
			last_log_ns = now;
			LOGI("source frame: have=%d ok=%d bad=%d transform=[%.2f %.2f]",
			     have_source ? 1 : 0, ok_count, bad_count, transform[0], transform[5]);
		}
	}

	bool
	pull_source_frame(JNIEnv *env, float out_transform[16])
	{
		std::lock_guard<std::mutex> lock(client_mutex);
		if (bridge.object == nullptr || env == nullptr) {
			return false;
		}
		glBindTexture(GL_TEXTURE_EXTERNAL_OES, source_texture.load());
		env->CallVoidMethod(bridge.object, bridge.update_tex_image);
		if (env->ExceptionCheck()) {
			env->ExceptionClear();
			return false;
		}
		jfloatArray arr = env->NewFloatArray(16);
		if (arr == nullptr) {
			return false;
		}
		bool ok = false;
		env->CallVoidMethod(bridge.object, bridge.get_transform_matrix, arr);
		if (!env->ExceptionCheck()) {
			env->GetFloatArrayRegion(arr, 0, 16, out_transform);
			ok = true;
		} else {
			env->ExceptionClear();
		}
		env->DeleteLocalRef(arr);
		return ok;
	}

	/**
	 * Re-centres the world-locked panel on the current gaze direction.
	 *
	 * Re-anchoring the app space at the head pose is the "recenter" behaviour a 3DoF
	 * viewer is expected to provide: the panel keeps its distance and size, only its
	 * placement relative to the wearer resets. Both the head position and its
	 * orientation have to go into the new space, otherwise the panel can drift off to
	 * one side after the wearer looks away and back.
	 */
	void
	apply_recenter(XrTime display_time)
	{
		if (session == XR_NULL_HANDLE || head_space == XR_NULL_HANDLE || app_space == XR_NULL_HANDLE) {
			return;
		}
		XrSpaceLocation location{XR_TYPE_SPACE_LOCATION};
		const XrResult r = xrLocateSpace(head_space, app_space, display_time, &location);
		// CV10 is a 3DoF headset: it reports orientation only, and requiring a valid
		// position here made recentring a no-op on the real device.
		if (XR_FAILED(r) || (location.locationFlags & XR_SPACE_LOCATION_ORIENTATION_VALID_BIT) == 0) {
			LOGI("recenter skipped: the head orientation is not valid yet");
			return;
		}
		if ((location.locationFlags & XR_SPACE_LOCATION_POSITION_VALID_BIT) == 0) {
			location.pose.position = {0.0f, 0.0f, 0.0f};
		}

		// head_in_app is the head pose expressed in the current app space. The new app
		// space sits at the head, so its pose relative to the LOCAL space is
		// app_in_local * head_in_app.
		const XrPosef app_in_local = pose_multiply(app_space_in_local, location.pose);

		XrReferenceSpaceCreateInfo info{XR_TYPE_REFERENCE_SPACE_CREATE_INFO};
		info.referenceSpaceType = reference_space_type;
		info.poseInReferenceSpace = app_in_local;

		XrSpace next = XR_NULL_HANDLE;
		if (XR_SUCCEEDED(xrCreateReferenceSpace(session, &info, &next))) {
			if (app_space != XR_NULL_HANDLE) {
				xrDestroySpace(app_space);
			}
			app_space = next;
			app_space_in_local = app_in_local;
			// The new app space is anchored on the head, so where the remote is being
			// held right now is the natural "cursor centre" for the new placement.
			// Dropping the captured aim makes the next sample re-capture it, which is
			// what the wearer expects after pressing recenter.
			aim_reference_valid = false;
			LOGI("recentered: pos=(%.2f,%.2f,%.2f)", app_in_local.position.x, app_in_local.position.y,
			     app_in_local.position.z);
		}
	}

	void
	teardown()
	{
		if (surface_texture != nullptr) {
			JNIEnv *env = nullptr;
			bool attached = false;
			if (vm != nullptr &&
			    vm->GetEnv(reinterpret_cast<void **>(&env), JNI_VERSION_1_6) == JNI_EDETACHED) {
				if (vm->AttachCurrentThread(&env, nullptr) == JNI_OK) {
					attached = true;
				}
			}
			if (env == nullptr && vm != nullptr) {
				vm->GetEnv(reinterpret_cast<void **>(&env), JNI_VERSION_1_6);
			}
			if (env != nullptr) {
				env->DeleteGlobalRef(surface_texture);
			}
			surface_texture = nullptr;
			if (attached) {
				vm->DetachCurrentThread();
			}
		}
		if (egl_display != EGL_NO_DISPLAY) {
			eglMakeCurrent(egl_display, egl_surface, egl_surface, egl_context);
		}
		if (quad_swapchain != XR_NULL_HANDLE) {
			xrDestroySwapchain(quad_swapchain);
			quad_swapchain = XR_NULL_HANDLE;
		}
		for (int hand = 0; hand < 2; ++hand) {
			if (aim_space[hand] != XR_NULL_HANDLE) {
				xrDestroySpace(aim_space[hand]);
				aim_space[hand] = XR_NULL_HANDLE;
			}
		}
		if (input_actionset != XR_NULL_HANDLE) {
			xrDestroyActionSet(input_actionset);
			input_actionset = XR_NULL_HANDLE;
		}
		if (head_space != XR_NULL_HANDLE) {
			xrDestroySpace(head_space);
			head_space = XR_NULL_HANDLE;
		}
		if (app_space != XR_NULL_HANDLE) {
			xrDestroySpace(app_space);
			app_space = XR_NULL_HANDLE;
		}
		if (session != XR_NULL_HANDLE) {
			xrDestroySession(session);
			session = XR_NULL_HANDLE;
		}
		if (instance != XR_NULL_HANDLE) {
			xrDestroyInstance(instance);
			instance = XR_NULL_HANDLE;
		}
		if (program != 0) {
			glDeleteProgram(program);
			program = 0;
		}
		if (fbo != 0) {
			glDeleteFramebuffers(1, &fbo);
			fbo = 0;
		}
		if (vbo != 0) {
			glDeleteBuffers(1, &vbo);
			vbo = 0;
		}
		if (vao != 0) {
			glDeleteVertexArrays(1, &vao);
			vao = 0;
		}
		const GLuint tex = source_texture.exchange(0);
		if (tex != 0) {
			glDeleteTextures(1, &tex);
		}
		if (egl_display != EGL_NO_DISPLAY) {
			eglMakeCurrent(egl_display, EGL_NO_SURFACE, EGL_NO_SURFACE, EGL_NO_CONTEXT);
			if (egl_surface != EGL_NO_SURFACE) eglDestroySurface(egl_display, egl_surface);
			if (egl_context != EGL_NO_CONTEXT) eglDestroyContext(egl_display, egl_context);
			eglTerminate(egl_display);
		}
		egl_surface = EGL_NO_SURFACE;
		egl_context = EGL_NO_CONTEXT;
		egl_display = EGL_NO_DISPLAY;
	}

	SurfaceTextureBridge bridge;
	jobject surface_texture = nullptr;
	std::thread thread;
	std::atomic<bool> running{false};
	std::atomic<bool> source_ready{false};
	std::atomic<bool> startup_failed{false};
	JavaVM *vm = nullptr;
	jobject activity_ref = nullptr;

	std::mutex source_mutex;
	std::mutex client_mutex;
	std::condition_variable source_cv;

	std::atomic<GLuint> source_texture{0};
	// Per-eye sizes the runtime recommends for this panel. Kept for logging only: the
	// quad buffer below is what actually gets sampled.
	std::atomic<int> recommended_eye_width[2] = {{0}, {0}};
	std::atomic<int> recommended_eye_height[2] = {{0}, {0}};
	std::atomic<int> requested_width{1920};
	std::atomic<int> requested_height{1080};
	std::atomic<int> max_swapchain_width{0};
	std::atomic<int> max_swapchain_height{0};
	std::atomic<float> screen_aspect{16.0f / 9.0f};
	std::atomic<float> screen_width_m{2.0f * 2.0f * 0.3443f};   // 2.0 m at 38 deg
	std::atomic<float> screen_height_m{2.0f * 2.0f * 0.3443f / (16.0f / 9.0f)};
	std::atomic<float> screen_distance_m{2.00f};
	std::atomic<float> screen_fov_deg{38.0f};
	std::atomic<float> screen_yaw_deg{0.0f};
	std::atomic<bool> recenter_requested{false};

	std::atomic<long long> frames_rendered{0};
	std::atomic<int64_t> last_frame_log_ns{0};
	std::atomic<int64_t> stats_start_ns{0};
	std::atomic<XrSessionState> session_state{kSessionUnknown};

	XrInstance instance = XR_NULL_HANDLE;
	XrSystemId system_id = XR_NULL_SYSTEM_ID;
	XrSession session = XR_NULL_HANDLE;
	XrSpace app_space = XR_NULL_HANDLE;
	XrSpace head_space = XR_NULL_HANDLE;
	/** Pose of app_space inside the LOCAL reference space; identity until a recenter. */
	XrPosef app_space_in_local = {{0.0f, 0.0f, 0.0f, 1.0f}, {0.0f, 0.0f, 0.0f}};
	XrSwapchain quad_swapchain = XR_NULL_HANDLE;
	XrReferenceSpaceType reference_space_type = XR_REFERENCE_SPACE_TYPE_LOCAL;
	std::vector<GLuint> quad_textures;
	std::atomic<int> quad_width{0};
	std::atomic<int> quad_height{0};
	PFN_xrGetOpenGLESGraphicsRequirementsKHR fn_get_gles_requirements = nullptr;

	EGLDisplay egl_display = EGL_NO_DISPLAY;
	EGLConfig egl_config = nullptr;
	EGLContext egl_context = EGL_NO_CONTEXT;
	EGLSurface egl_surface = EGL_NO_SURFACE;

	GLuint program = 0;
	GLuint vao = 0;
	GLuint vbo = 0;
	GLuint fbo = 0;
	GLint uniform_texture = -1;
	GLint uniform_tex_matrix = -1;

	// The reported size is only valid once init_swapchain ran.
	std::atomic<bool> size_valid{false};
// ---- XR input (phone controller / CF20 / Xbox pad) -------------------
//
// MONADO already ingests every CV10 remote: the phone-as-controller overlay
// feeds /user/hand/{left,right} through the huawei/controller profile, and a
// Bluetooth CF20 arrives on the same profile. An Android gamepad is exposed
// separately on /user/gamepad with microsoft/xbox_controller. None of that
// needs Android input plumbing, so none of it depends on a virtual display
// having an InputReader viewport -- which is exactly why the platform cursor
// and the mouse-to-display association die in glasses mode.
XrActionSet input_actionset = XR_NULL_HANDLE;
XrAction act_trackpad = XR_NULL_HANDLE;      // VECTOR2F, -1..1
XrAction act_trackpad_touch = XR_NULL_HANDLE;
XrAction act_trackpad_click = XR_NULL_HANDLE;
XrAction act_stick = XR_NULL_HANDLE;         // VECTOR2F, -1..1
XrAction act_click = XR_NULL_HANDLE;         // BOOLEAN
XrAction act_back = XR_NULL_HANDLE;          // BOOLEAN
XrAction act_menu = XR_NULL_HANDLE;          // BOOLEAN
XrAction act_aim = XR_NULL_HANDLE;           // pose, optional
	XrSpace aim_space[2] = {XR_NULL_HANDLE, XR_NULL_HANDLE};

// Published to Java. Written on the render thread only.
std::mutex pointer_mutex;
float pointer_u = 0.5f;
float pointer_v = 0.5f;
bool pointer_visible = false;
bool pointer_click = false;
bool pointer_back = false;
bool pointer_menu = false;

// The aim direction captured when the panel appeared, treated as "cursor centre".
// A CV10 remote carries a constant pitch bias close to the panel's half-height, so
// only aim movement relative to this reference is mapped onto the panel.
XrVector3f aim_reference = {0.0f, 0.0f, -1.0f};
bool aim_reference_valid = false;

// Latched so the Java side sees a one-frame edge on click only; back and menu
// are published as levels because Java already debounces them per keypress.
bool last_click = false;
int64_t last_stick_ns = 0;
XrPath hand_paths[2] = {XR_NULL_PATH, XR_NULL_PATH};

uint32_t
hand_count() const
{
return (hand_paths[0] != XR_NULL_PATH && hand_paths[1] != XR_NULL_PATH) ? 2u : 0u;
}

static float
clamp01(float value)
{
return value < 0.0f ? 0.0f : (value > 1.0f ? 1.0f : value);
}

};

std::mutex g_client_mutex;
std::shared_ptr<GlassesClient> g_client;

/**
 * Snapshot of the live client, or nullptr.
 *
 * <p>Returns a shared_ptr on purpose: holding the mutex only for the copy protects
 * the pointer value, not the object. nativeStop() moves the client out under the
 * mutex and then runs stop() + the destructor outside it, so any caller that kept a
 * raw pointer could use the object after it was freed. Callers now keep this
 * snapshot alive for as long as they touch the client.
 */
std::shared_ptr<GlassesClient>
current_client()
{
	std::lock_guard<std::mutex> lock(g_client_mutex);
	return g_client;
}

} // namespace

extern "C" {

JNIEXPORT jint JNICALL
JNI_OnLoad(JavaVM *, void *)
{
	LOGI("JNI_OnLoad");
	return JNI_VERSION_1_6;
}

JNIEXPORT jlong JNICALL
Java_com_armyja_boxscreen_OpenXrGlasses_nativeStart(JNIEnv *env, jclass, jobject activity, jint width,
                                                    jint height)
{
	// The already-running check and the publish are separate critical sections: start()
	// blocks for up to 30 s waiting on the render thread, and holding g_client_mutex
	// across that would stall every other JNI entry point for the whole startup.
	{
		std::lock_guard<std::mutex> lock(g_client_mutex);
		if (g_client != nullptr) {
			set_error("an OpenXR glasses session is already running");
			return 0;
		}
	}
	auto client = std::make_shared<GlassesClient>();
	client->set_requested_size(width, height);
	if (!client->start(env, activity)) {
		client->stop();
		return 0;
	}
	{
		std::lock_guard<std::mutex> lock(g_client_mutex);
		g_client = client;
	}
	return 1;
}

JNIEXPORT void JNICALL
Java_com_armyja_boxscreen_OpenXrGlasses_nativeStop(JNIEnv *, jclass, jlong)
{
	std::shared_ptr<GlassesClient> client;
	{
		std::lock_guard<std::mutex> lock(g_client_mutex);
		client = std::move(g_client);
	}
	if (client != nullptr) {
		client->stop();
	}
}

JNIEXPORT jint JNICALL
Java_com_armyja_boxscreen_OpenXrGlasses_nativeSourceTexture(JNIEnv *, jclass, jlong)
{
	std::shared_ptr<GlassesClient> client = current_client();
	return client == nullptr ? 0 : static_cast<jint>(client->source_texture_id());
}

JNIEXPORT jobject JNICALL
Java_com_armyja_boxscreen_OpenXrGlasses_nativeSurfaceTexture(JNIEnv *env, jclass, jlong)
{
	std::shared_ptr<GlassesClient> client = current_client();
	jobject texture = client == nullptr ? nullptr : client->surface_texture_ref();
	return texture == nullptr ? nullptr : env->NewLocalRef(texture);
}

JNIEXPORT void JNICALL
Java_com_armyja_boxscreen_OpenXrGlasses_nativeSetScreen(JNIEnv *, jclass, jlong, jfloat aspect_ratio,
                                                        jfloat distance_m, jfloat horizontal_fov_deg,
                                                        jfloat yaw_deg)
{
	std::shared_ptr<GlassesClient> client = current_client();
	if (client != nullptr) {
		client->set_screen(aspect_ratio, distance_m, horizontal_fov_deg, yaw_deg);
	}
}

JNIEXPORT void JNICALL
Java_com_armyja_boxscreen_OpenXrGlasses_nativeRecenter(JNIEnv *, jclass, jlong)
{
	std::shared_ptr<GlassesClient> client = current_client();
	if (client != nullptr) {
		client->request_recenter();
	}
}

/**
 * Publishes the remote pointer as {u, v, visible, click, back, menu}.
 *
 * <p>u/v are panel-normalised (0..1) and the three flags are one-frame edges, so the
 * caller can act on them without debouncing. The values come from the OpenXR action
 * set, which means they arrive regardless of whether the wearer is using the
 * phone-as-controller overlay, a Bluetooth CF20 or a gamepad.
 */
JNIEXPORT jfloatArray JNICALL
Java_com_armyja_boxscreen_OpenXrGlasses_nativePointerState(JNIEnv *env, jclass, jlong handle)
{
jfloatArray out = env->NewFloatArray(6);
if (out == nullptr) {
return nullptr;
}
float values[6] = {0.5f, 0.5f, 0.0f, 0.0f, 0.0f, 0.0f};
(void)handle;
// current_client() now returns a shared_ptr, which keeps the client alive for the
// duration of this call even if nativeStop() runs concurrently. Holding
// g_client_mutex here as well would self-deadlock, since current_client() takes it.
{
std::shared_ptr<GlassesClient> client = current_client();
if (client != nullptr) {
client->pointer_state(values);
}
}
env->SetFloatArrayRegion(out, 0, 6, values);
return out;
}

JNIEXPORT jfloatArray JNICALL
Java_com_armyja_boxscreen_OpenXrGlasses_nativeScreenGeometry(JNIEnv *env, jclass, jlong)
{
	jfloatArray out = env->NewFloatArray(4);
	if (out == nullptr) {
		return nullptr;
	}
	jfloat values[4] = {0.0f, 0.0f, 0.0f, 0.0f};
	std::shared_ptr<GlassesClient> client = current_client();
	if (client != nullptr) {
		client->screen_geometry(values);
	}
	env->SetFloatArrayRegion(out, 0, 4, values);
	return out;
}

JNIEXPORT jstring JNICALL
Java_com_armyja_boxscreen_OpenXrGlasses_nativeStats(JNIEnv *env, jclass, jlong)
{
	std::shared_ptr<GlassesClient> client = current_client();
	const std::string text = client == nullptr ? std::string("state=STOPPED") : client->stats();
	return env->NewStringUTF(text.c_str());
}

JNIEXPORT jstring JNICALL
Java_com_armyja_boxscreen_OpenXrGlasses_nativeLastError(JNIEnv *env, jclass)
{
	return env->NewStringUTF(get_error().c_str());
}

} // extern "C"
