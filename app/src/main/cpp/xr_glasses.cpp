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
// 4x4 matrix helpers (column-major, as GLSL expects)
// ---------------------------------------------------------------------------

struct Mat4 {
	float m[16];

	static Mat4
	identity()
	{
		Mat4 out{};
		out.m[0] = out.m[5] = out.m[10] = out.m[15] = 1.0f;
		return out;
	}
};

/** out = a * b */
Mat4
mat4_mul(const Mat4 &a, const Mat4 &b)
{
	Mat4 out{};
	for (int col = 0; col < 4; ++col) {
		for (int row = 0; row < 4; ++row) {
			float sum = 0.0f;
			for (int k = 0; k < 4; ++k) {
				sum += a.m[k * 4 + row] * b.m[col * 4 + k];
			}
			out.m[col * 4 + row] = sum;
		}
	}
	return out;
}

/**
 * Inverse of a rigid transform expressed as (position, quaternion).
 *
 * The view matrix is the inverse of the eye pose: R^T for the rotation and
 * -R^T * t for the translation. Building it directly from the quaternion avoids
 * a general 4x4 inverse and keeps the rotation orthonormal.
 */
Mat4
mat4_view_from_pose(const XrPosef &pose)
{
	const XrQuaternionf q = pose.orientation;
	const float xx = q.x * q.x;
	const float yy = q.y * q.y;
	const float zz = q.z * q.z;
	const float xy = q.x * q.y;
	const float xz = q.x * q.z;
	const float yz = q.y * q.z;
	const float wx = q.w * q.x;
	const float wy = q.w * q.y;
	const float wz = q.w * q.z;

	// Rotation matrix R (row-major conceptual, stored column-major below).
	const float r00 = 1.0f - 2.0f * (yy + zz);
	const float r01 = 2.0f * (xy - wz);
	const float r02 = 2.0f * (xz + wy);
	const float r10 = 2.0f * (xy + wz);
	const float r11 = 1.0f - 2.0f * (xx + zz);
	const float r12 = 2.0f * (yz - wx);
	const float r20 = 2.0f * (xz - wy);
	const float r21 = 2.0f * (yz + wx);
	const float r22 = 1.0f - 2.0f * (xx + yy);

	const float tx = pose.position.x;
	const float ty = pose.position.y;
	const float tz = pose.position.z;

	// R^T is the inverse rotation; translation becomes -R^T * t.
	Mat4 out{};
	out.m[0] = r00;
	out.m[1] = r01;
	out.m[2] = r02;
	out.m[3] = 0.0f;
	out.m[4] = r10;
	out.m[5] = r11;
	out.m[6] = r12;
	out.m[7] = 0.0f;
	out.m[8] = r20;
	out.m[9] = r21;
	out.m[10] = r22;
	out.m[11] = 0.0f;
	out.m[12] = -(r00 * tx + r10 * ty + r20 * tz);
	out.m[13] = -(r01 * tx + r11 * ty + r21 * tz);
	out.m[14] = -(r02 * tx + r12 * ty + r22 * tz);
	out.m[15] = 1.0f;
	return out;
}

/**
 * Perspective projection from an OpenXR asymmetry FOV.
 *
 * OpenXR angles are signed: angleLeft is negative, angleRight positive, and the
 * Y pair is inverted relative to GL (angleUp positive). Tangents map straight
 * onto the off-centre frustum terms.
 */
Mat4
mat4_projection_from_fov(const XrFovf &fov, float near_z, float far_z)
{
	const float tan_left = std::tan(fov.angleLeft);
	const float tan_right = std::tan(fov.angleRight);
	const float tan_down = std::tan(fov.angleDown);
	const float tan_up = std::tan(fov.angleUp);

	const float tan_width = tan_right - tan_left;
	const float tan_height = tan_up - tan_down;
	if (!(tan_width > 1e-6f) || !(tan_height > 1e-6f)) {
		return Mat4::identity();
	}

	const float near_minus_far = near_z - far_z;

	Mat4 out{};
	out.m[0] = 2.0f / tan_width;
	out.m[5] = 2.0f / tan_height;
	out.m[8] = (tan_right + tan_left) / tan_width;
	out.m[9] = (tan_up + tan_down) / tan_height;
	out.m[10] = (far_z + near_z) / near_minus_far;
	out.m[11] = -1.0f;
	out.m[14] = (2.0f * far_z * near_z) / near_minus_far;
	return out;
}

// ---------------------------------------------------------------------------
// GL
// ---------------------------------------------------------------------------

const char *kVertexShader = R"GLSL(#version 300 es
in vec2 aPos;
in vec2 aUv;
uniform mat4 uTexMatrix;
uniform mat4 uMvp;
out vec2 vUv;
void main() {
	vUv = (uTexMatrix * vec4(aUv, 0.0, 1.0)).xy;
	gl_Position = uMvp * vec4(aPos, 0.0, 1.0);
}
)GLSL";

const char *kFragmentShader = R"GLSL(#version 300 es
#extension GL_OES_EGL_image_external_essl3 : require
precision mediump float;
uniform samplerExternalOES uTex;
in vec2 vUv;
out vec4 oColor;
void main() {
	oColor = texture(uTex, vUv);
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
		         session_state_name(session_state.load()), rendered, fps, eye_width[0].load(),
		         eye_height[0].load(), static_cast<unsigned>(source_texture.load()));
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
	jobject carrier_surface_texture_ref() const { return carrier_surface_texture; }
	void set_carrier_visible(bool visible) { carrier_visible.store(visible); }

	/**
	 * Asks the render thread to create the overlay texture and waits for it.
	 *
	 * <p>glGenTextures needs the EGL context that is only current on the render
	 * thread, so a direct call from the UI thread cannot work: it returned 0 and the
	 * desktop overlay silently disappeared.
	 */
	jobject request_carrier_texture(JNIEnv *env)
	{
		if (carrier_surface_texture != nullptr) {
			return env->NewLocalRef(carrier_surface_texture);
		}
		if (!running.load()) {
			return nullptr;
		}
		carrier_requested.store(true);
		// The render loop services the request at the top of each frame; 90 Hz means
		// this resolves in a few milliseconds.
		const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(2);
		while (carrier_surface_texture == nullptr && running.load() &&
		       std::chrono::steady_clock::now() < deadline) {
			std::this_thread::sleep_for(std::chrono::milliseconds(5));
		}
		if (carrier_surface_texture == nullptr) {
			set_error("the render thread did not create the desktop overlay texture");
			return nullptr;
		}
		return env->NewLocalRef(carrier_surface_texture);
	}
	GLuint source_texture_id() const { return source_texture.load(); }
	int swapchain_width_px() const { return eye_width[0].load(); }
	int swapchain_height_px() const { return eye_height[0].load(); }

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
		return init_loader(env) && init_instance() && init_egl() && init_source_texture(env) &&
		       init_session() && init_swapchain() && init_gl();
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

	/**
	 * Creates the second SurfaceTexture used for the BoxScreen desktop overlay.
	 *
	 * <p>Called lazily from Java the first time the desktop is shown, so a session
	 * that only renders an app never allocates it.
	 */
	bool
	init_carrier(JNIEnv *env)
	{
		if (carrier_surface_texture != nullptr) {
			return true;
		}
		GLuint texture = 0;
		glGenTextures(1, &texture);
		if (texture == 0) {
			set_error("could not create the desktop overlay texture");
			return false;
		}
		glBindTexture(GL_TEXTURE_EXTERNAL_OES, texture);
		glTexParameteri(GL_TEXTURE_EXTERNAL_OES, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
		glTexParameteri(GL_TEXTURE_EXTERNAL_OES, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
		glTexParameteri(GL_TEXTURE_EXTERNAL_OES, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
		glTexParameteri(GL_TEXTURE_EXTERNAL_OES, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
		glBindTexture(GL_TEXTURE_EXTERNAL_OES, 0);

		jclass st_class = env->FindClass("android/graphics/SurfaceTexture");
		if (st_class == nullptr) {
			env->ExceptionClear();
			glDeleteTextures(1, &texture);
			set_error("android.graphics.SurfaceTexture is unavailable for the overlay");
			return false;
		}
		jmethodID ctor = env->GetMethodID(st_class, "<init>", "(I)V");
		if (ctor == nullptr) {
			env->ExceptionClear();
			glDeleteTextures(1, &texture);
			set_error("SurfaceTexture(int) constructor is unavailable for the overlay");
			return false;
		}
		jobject local = env->NewObject(st_class, ctor, static_cast<jint>(texture));
		if (local == nullptr || env->ExceptionCheck()) {
			env->ExceptionClear();
			glDeleteTextures(1, &texture);
			set_error("could not create the overlay SurfaceTexture");
			return false;
		}
		carrier_surface_texture = static_cast<jobject>(env->NewGlobalRef(local));
		env->DeleteLocalRef(local);
		env->DeleteLocalRef(st_class);
		if (carrier_surface_texture == nullptr) {
			glDeleteTextures(1, &texture);
			set_error("could not keep a reference to the overlay SurfaceTexture");
			return false;
		}
		carrier_texture.store(texture);
		LOGI("desktop overlay texture ready");
		return init_carrier_swapchain();
	}

	/** Swapchain the desktop overlay is copied into before it is submitted as a layer. */
	bool
	init_carrier_swapchain()
	{
		if (carrier_swapchain != XR_NULL_HANDLE) {
			return true;
		}
		int width = eye_width[0].load();
		int height = eye_height[0].load();
		if (width <= 0 || height <= 0) {
			width = requested_width.load();
			height = requested_height.load();
		}
		const int max_w = max_swapchain_width.load();
		const int max_h = max_swapchain_height.load();
		if (max_w > 0 && width > max_w) width = max_w;
		if (max_h > 0 && height > max_h) height = max_h;

		XrSwapchainCreateInfo sci{XR_TYPE_SWAPCHAIN_CREATE_INFO};
		sci.usageFlags = XR_SWAPCHAIN_USAGE_SAMPLED_BIT | XR_SWAPCHAIN_USAGE_COLOR_ATTACHMENT_BIT;
		sci.format = swapchain_format;
		sci.sampleCount = 1;
		sci.width = static_cast<uint32_t>(width);
		sci.height = static_cast<uint32_t>(height);
		sci.faceCount = 1;
		sci.arraySize = 1;
		sci.mipCount = 1;
		const XrResult r = xrCreateSwapchain(session, &sci, &carrier_swapchain);
		if (XR_FAILED(r)) {
			set_error(std::string("xrCreateSwapchain(carrier) -> ") + describe_result(r));
			return false;
		}
		uint32_t image_count = 0;
		if (XR_FAILED(xrEnumerateSwapchainImages(carrier_swapchain, 0, &image_count, nullptr)) ||
		    image_count == 0 || image_count > kMaxSwapchainImages) {
			set_error("unexpected carrier swapchain image count");
			return false;
		}
		std::vector<XrSwapchainImageOpenGLESKHR> images(image_count,
		                                               {XR_TYPE_SWAPCHAIN_IMAGE_OPENGL_ES_KHR});
		if (XR_FAILED(xrEnumerateSwapchainImages(
		        carrier_swapchain, image_count, &image_count,
		        reinterpret_cast<XrSwapchainImageBaseHeader *>(images.data())))) {
			set_error("could not enumerate the carrier swapchain images");
			return false;
		}
		carrier_images.clear();
		for (uint32_t i = 0; i < image_count; ++i) {
			carrier_images.push_back(images[i].image);
		}
		carrier_width.store(width);
		carrier_height.store(height);
		LOGI("desktop overlay swapchain %dx%d images=%u", width, height, image_count);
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
								eye_width[eye].store(static_cast<int>(rw));
								eye_height[eye].store(static_cast<int>(rh));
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

		// A projection layer needs one swapchain per eye, each rendered at the
		// resolution the runtime recommends for that eye. The older single-panel
		// quad path shared one 1920x1080 buffer between both eyes, which left each
		// eye with roughly 960 px of horizontal content against a 1600 px panel:
		// the whole image was downsampled and text never resolved.
		swapchain_format = chosen;
		for (int eye = 0; eye < 2; ++eye) {
			XrSwapchainCreateInfo sci{XR_TYPE_SWAPCHAIN_CREATE_INFO};
			sci.usageFlags = XR_SWAPCHAIN_USAGE_SAMPLED_BIT | XR_SWAPCHAIN_USAGE_COLOR_ATTACHMENT_BIT;
			sci.format = chosen;
			sci.sampleCount = 1;

			int width = eye_width[eye].load();
			int height = eye_height[eye].load();
			if (width <= 0 || height <= 0) {
				width = requested_width.load();
				height = requested_height.load();
			}
			const int max_w = max_swapchain_width.load();
			const int max_h = max_swapchain_height.load();
			if (max_w > 0 && width > max_w) width = max_w;
			if (max_h > 0 && height > max_h) height = max_h;

			sci.width = static_cast<uint32_t>(width);
			sci.height = static_cast<uint32_t>(height);
			sci.faceCount = 1;
			sci.arraySize = 1;
			sci.mipCount = 1;
			r = xrCreateSwapchain(session, &sci, &eye_swapchain[eye]);
			if (XR_FAILED(r)) {
				set_error(std::string("xrCreateSwapchain(eye ") + std::to_string(eye) + ") -> " +
				          describe_result(r));
				return false;
			}

			uint32_t image_count = 0;
			r = xrEnumerateSwapchainImages(eye_swapchain[eye], 0, &image_count, nullptr);
			if (XR_FAILED(r) || image_count == 0 || image_count > kMaxSwapchainImages) {
				set_error("unexpected swapchain image count");
				return false;
			}
			std::vector<XrSwapchainImageOpenGLESKHR> images(image_count,
			                                               {XR_TYPE_SWAPCHAIN_IMAGE_OPENGL_ES_KHR});
			r = xrEnumerateSwapchainImages(eye_swapchain[eye], image_count, &image_count,
			                               reinterpret_cast<XrSwapchainImageBaseHeader *>(images.data()));
			if (XR_FAILED(r)) {
				set_error(std::string("xrEnumerateSwapchainImages -> ") + describe_result(r));
				return false;
			}
			eye_textures[eye].clear();
			for (uint32_t i = 0; i < image_count; ++i) {
				eye_textures[eye].push_back(images[i].image);
			}
			eye_width[eye].store(width);
			eye_height[eye].store(height);
			LOGI("swapchain eye%d %dx%d format=0x%llx images=%u", eye, width, height,
			     static_cast<long long>(chosen), image_count);
		}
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
		uniform_mvp = glGetUniformLocation(program, "uMvp");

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

			// Creating the overlay texture needs this thread's EGL context.
			if (carrier_requested.exchange(false) && carrier_surface_texture == nullptr) {
				if (!init_carrier(env)) {
					LOGE("could not create the desktop overlay texture");
				}
			}

			bool rendered = false;
			XrCompositionLayerProjection projection{XR_TYPE_COMPOSITION_LAYER_PROJECTION};
			XrCompositionLayerProjectionView projection_views[2] = {
			    {XR_TYPE_COMPOSITION_LAYER_PROJECTION_VIEW},
			    {XR_TYPE_COMPOSITION_LAYER_PROJECTION_VIEW},
			};
			uint32_t rendered_eye_index[2] = {0, 0};

			if (frame_state.shouldRender) {
				rendered = render_frame(env, frame_state.predictedDisplayTime, projection, projection_views,
				                        rendered_eye_index);
			}

			// The desktop overlay rides on top of the app layer. It is a quad in the
			// same app space as the projection panel, so it follows head motion with it.
			XrCompositionLayerQuad carrier_quad{XR_TYPE_COMPOSITION_LAYER_QUAD};
			const XrCompositionLayerBaseHeader *layers[2] = {nullptr, nullptr};
			XrFrameEndInfo end_info{XR_TYPE_FRAME_END_INFO};
			end_info.displayTime = frame_state.predictedDisplayTime;
			end_info.environmentBlendMode = XR_ENVIRONMENT_BLEND_MODE_OPAQUE;
			end_info.layerCount = 0;
			end_info.layers = layers;
			if (rendered) {
				layers[0] = reinterpret_cast<const XrCompositionLayerBaseHeader *>(&projection);
				end_info.layerCount = 1;
				if (carrier_visible.load() && carrier_texture.load() != 0) {
					build_carrier_quad(carrier_quad);
					layers[1] = reinterpret_cast<const XrCompositionLayerBaseHeader *>(&carrier_quad);
					end_info.layerCount = 2;
				}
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
	 * Locates both eye views and renders the world-locked screen into each eye's
	 * swapchain, filling in the projection layer for xrEndFrame.
	 */
	bool
	render_frame(JNIEnv *env,
	             XrTime display_time,
	             XrCompositionLayerProjection &projection,
	             XrCompositionLayerProjectionView projection_views[2],
	             uint32_t rendered_eye_index[2])
	{
		XrViewLocateInfo locate{XR_TYPE_VIEW_LOCATE_INFO};
		locate.viewConfigurationType = XR_VIEW_CONFIGURATION_TYPE_PRIMARY_STEREO;
		locate.displayTime = display_time;
		locate.space = app_space;

		XrViewState view_state{XR_TYPE_VIEW_STATE};
		XrView views[2] = {{XR_TYPE_VIEW}, {XR_TYPE_VIEW}};
		uint32_t view_count = 0;
		const XrResult locate_result = xrLocateViews(session, &locate, &view_state, 2, &view_count, views);
		if (XR_FAILED(locate_result) || view_count < 2) {
			// Skip this frame rather than submit a projection layer without valid
			// per-eye poses; the runtime rejects the latter.
			return false;
		}
		if ((view_state.viewStateFlags & XR_VIEW_STATE_ORIENTATION_VALID_BIT) == 0) {
			return false;
		}

		float transform[16] = {1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1};
		const bool have_source = pull_source_frame(env, transform);

		bool ok = true;
		for (int eye = 0; eye < 2; ++eye) {
			if (!render_eye(env, eye, views[eye], transform, have_source, rendered_eye_index[eye])) {
				ok = false;
				break;
			}
			projection_views[eye].pose = views[eye].pose;
			projection_views[eye].fov = views[eye].fov;
			projection_views[eye].subImage.swapchain = eye_swapchain[eye];
			projection_views[eye].subImage.imageRect.offset = {0, 0};
			projection_views[eye].subImage.imageRect.extent = {eye_width[eye].load(),
			                                                  eye_height[eye].load()};
			projection_views[eye].subImage.imageArrayIndex = 0;
		}

		// Copy the desktop into its own swapchain. The overlay layer needs a real
		// swapchain image; an external OES texture cannot be attached to a layer
		// directly, so this blit is the price of compositing the desktop.
		if (carrier_visible.load() && carrier_texture.load() != 0 && carrier_swapchain != XR_NULL_HANDLE) {
			draw_carrier(env);
		}

		// Both eyes must be released before xrEndFrame: the runtime samples the
		// images from the layer, so a held acquire stalls the next frame.
		if (ok) {
			release_swapchain_image(0);
			release_swapchain_image(1);
		} else {
			return false;
		}

		projection.space = app_space;
		projection.viewCount = 2;
		projection.views = projection_views;
		projection.layerFlags = 0;
		return true;
	}

	/**
	 * Draws one eye into its own swapchain image.
	 *
	 * Each eye gets the full virtual display, seen through that eye's own view and
	 * projection matrices. This is what makes text resolve: the panel's native
	 * per-eye resolution bounds the sampling, not a buffer halved between eyes.
	 */
	bool
	render_eye(JNIEnv *env, int eye, const XrView &view, const float transform[16], bool have_source,
	           uint32_t &out_image_index)
	{
		uint32_t image_index = 0;
		XrSwapchainImageAcquireInfo acquire{XR_TYPE_SWAPCHAIN_IMAGE_ACQUIRE_INFO};
		if (XR_FAILED(xrAcquireSwapchainImage(eye_swapchain[eye], &acquire, &image_index))) {
			return false;
		}
		XrSwapchainImageWaitInfo wait_image{XR_TYPE_SWAPCHAIN_IMAGE_WAIT_INFO};
		wait_image.timeout = XR_INFINITE_DURATION;
		if (XR_FAILED(xrWaitSwapchainImage(eye_swapchain[eye], &wait_image))) {
			release_swapchain_image(eye);
			return false;
		}
		if (image_index >= eye_textures[eye].size()) {
			release_swapchain_image(eye);
			return false;
		}

		const int w = eye_width[eye].load();
		const int h = eye_height[eye].load();

		glBindFramebuffer(GL_FRAMEBUFFER, fbo);
		glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D,
		                       eye_textures[eye][image_index], 0);
		if (glCheckFramebufferStatus(GL_FRAMEBUFFER) != GL_FRAMEBUFFER_COMPLETE) {
			LOGE("the swapchain image is not framebuffer complete (eye %d)", eye);
			glBindFramebuffer(GL_FRAMEBUFFER, 0);
			release_swapchain_image(eye);
			return false;
		}

		glViewport(0, 0, w, h);
		glClearColor(0.0f, 0.0f, 0.0f, 1.0f);
		glClear(GL_COLOR_BUFFER_BIT);

		if (have_source) {
			const Mat4 view_mat = mat4_view_from_pose(view.pose);
			const Mat4 proj_mat = mat4_projection_from_fov(view.fov, kNearZ, kFarZ);
			const Mat4 model_mat = build_screen_model(view);
			const Mat4 mvp = mat4_mul(mat4_mul(proj_mat, view_mat), model_mat);

			glUseProgram(program);
			glActiveTexture(GL_TEXTURE0);
			glBindTexture(GL_TEXTURE_EXTERNAL_OES, source_texture.load());
			glUniform1i(uniform_texture, 0);
			glUniformMatrix4fv(uniform_tex_matrix, 1, GL_FALSE, transform);
			glUniformMatrix4fv(uniform_mvp, 1, GL_FALSE, mvp.m);
			glBindVertexArray(vao);
			glDrawArrays(GL_TRIANGLE_STRIP, 0, 4);
			glBindVertexArray(0);
			glBindTexture(GL_TEXTURE_EXTERNAL_OES, 0);
		}

		glBindFramebuffer(GL_FRAMEBUFFER, 0);
		out_image_index = image_index;
		return true;
	}

	/**
	 * Model matrix for the world-locked panel in the app reference space.
	 *
	 * The quad is centred on the origin facing +Z toward the viewer, offset by the
	 * screen pose. a view is unused here but keeps the call site parallel with the
	 * per-eye code above.
	 */
	Mat4
	build_screen_model(const XrView &view) const
	{
		(void)view;
		const float yaw = screen_yaw_deg.load() * 3.14159265358979f / 180.0f;
		const float half = yaw * 0.5f;

		Mat4 out{};
		const float c = std::cos(half);
		const float s = std::sin(half);
		// Rotation about Y by yaw.
		const float r00 = c;
		const float r02 = s;
		const float r20 = -s;
		const float r22 = c;

		const float sx = screen_width_m.load() * 0.5f;
		const float sy = screen_height_m.load() * 0.5f;
		const float dist = -screen_distance_m.load();
		const float offy = kVerticalOffsetM;

		// model = T(0, offy, dist) * R_y(yaw) * S(halfWidth, halfHeight, 1)
		// Column 0/1 are the rotated X/Y axes scaled by half-extent; column 2 is
		// the unit Z axis (the quad is flat, so Z needs no scale).
		out.m[0] = r00 * sx;
		out.m[1] = 0.0f;
		out.m[2] = r20 * sx;
		out.m[3] = 0.0f;
		out.m[4] = 0.0f;
		out.m[5] = sy;
		out.m[6] = 0.0f;
		out.m[7] = 0.0f;
		out.m[8] = r02;
		out.m[9] = 0.0f;
		out.m[10] = r22;
		out.m[11] = 0.0f;
		out.m[12] = 0.0f;
		out.m[13] = offy;
		out.m[14] = dist;
		out.m[15] = 1.0f;
		return out;
	}

	void
	release_swapchain_image(int eye)
	{
		XrSwapchainImageReleaseInfo release{XR_TYPE_SWAPCHAIN_IMAGE_RELEASE_INFO};
		xrReleaseSwapchainImage(eye_swapchain[eye], &release);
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
		if (XR_FAILED(r) || (location.locationFlags & XR_SPACE_LOCATION_ORIENTATION_VALID_BIT) == 0 ||
		    (location.locationFlags & XR_SPACE_LOCATION_POSITION_VALID_BIT) == 0) {
			LOGI("recenter skipped: the head pose is not valid yet");
			return;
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
			LOGI("recentered: pos=(%.2f,%.2f,%.2f)", app_in_local.position.x, app_in_local.position.y,
			     app_in_local.position.z);
		}
	}

	/**
	 * Blits the desktop external texture into the overlay swapchain.
	 *
	 * <p>Uses the same shader as the eye pass but an identity MVP, so the overlay
	 * fills its target exactly. The transform matrix from SurfaceTexture is applied
	 * by the vertex shader, which keeps the desktop upright regardless of how the
	 * producer wrote it.
	 */
	void
	draw_carrier(JNIEnv *env)
	{
		uint32_t image_index = 0;
		const XrSwapchainImageAcquireInfo acquire{XR_TYPE_SWAPCHAIN_IMAGE_ACQUIRE_INFO};
		if (XR_FAILED(xrAcquireSwapchainImage(carrier_swapchain, &acquire, &image_index))) {
			return;
		}
		XrSwapchainImageWaitInfo wait_image{XR_TYPE_SWAPCHAIN_IMAGE_WAIT_INFO};
		wait_image.timeout = XR_INFINITE_DURATION;
		if (XR_FAILED(xrWaitSwapchainImage(carrier_swapchain, &wait_image))) {
			const XrSwapchainImageReleaseInfo release{XR_TYPE_SWAPCHAIN_IMAGE_RELEASE_INFO};
			xrReleaseSwapchainImage(carrier_swapchain, &release);
			return;
		}
		if (image_index >= carrier_images.size()) {
			const XrSwapchainImageReleaseInfo release{XR_TYPE_SWAPCHAIN_IMAGE_RELEASE_INFO};
			xrReleaseSwapchainImage(carrier_swapchain, &release);
			return;
		}

		float transform[16] = {1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1};
		pull_carrier_frame(env, transform);

		glBindFramebuffer(GL_FRAMEBUFFER, fbo);
		glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D,
		                       carrier_images[image_index], 0);
		if (glCheckFramebufferStatus(GL_FRAMEBUFFER) == GL_FRAMEBUFFER_COMPLETE) {
			glViewport(0, 0, carrier_width.load(), carrier_height.load());
			glClearColor(0.0f, 0.0f, 0.0f, 0.0f);
			glClear(GL_COLOR_BUFFER_BIT);

			const Mat4 mvp = Mat4::identity();
			glUseProgram(program);
			glActiveTexture(GL_TEXTURE0);
			glBindTexture(GL_TEXTURE_EXTERNAL_OES, carrier_texture.load());
			glUniform1i(uniform_texture, 0);
			glUniformMatrix4fv(uniform_tex_matrix, 1, GL_FALSE, transform);
			glUniformMatrix4fv(uniform_mvp, 1, GL_FALSE, mvp.m);
			glBindVertexArray(vao);
			glDrawArrays(GL_TRIANGLE_STRIP, 0, 4);
			glBindVertexArray(0);
			glBindTexture(GL_TEXTURE_EXTERNAL_OES, 0);
		}
		glBindFramebuffer(GL_FRAMEBUFFER, 0);
		glFlush();

		const XrSwapchainImageReleaseInfo release{XR_TYPE_SWAPCHAIN_IMAGE_RELEASE_INFO};
		xrReleaseSwapchainImage(carrier_swapchain, &release);
	}

	/** Updates the desktop SurfaceTexture and reads back its stream transform. */
	void
	pull_carrier_frame(JNIEnv *env, float out_transform[16])
	{
		if (carrier_surface_texture == nullptr || env == nullptr) {
			return;
		}
		glBindTexture(GL_TEXTURE_EXTERNAL_OES, carrier_texture.load());
		env->CallVoidMethod(carrier_surface_texture, bridge.update_tex_image);
		if (env->ExceptionCheck()) {
			env->ExceptionClear();
			return;
		}
		jfloatArray arr = env->NewFloatArray(16);
		if (arr == nullptr) {
			return;
		}
		env->CallVoidMethod(carrier_surface_texture, bridge.get_transform_matrix, arr);
		if (!env->ExceptionCheck()) {
			env->GetFloatArrayRegion(arr, 0, 16, out_transform);
		} else {
			env->ExceptionClear();
		}
		env->DeleteLocalRef(arr);
	}

	/**
	 * Quad layer for the BoxScreen desktop overlay.
	 *
	 * <p>It is drawn slightly in front of the panel and lifted by the same vertical
	 * offset, so the two layers stay coplanar from the wearer's point of view and the
	 * pointer lines up with the app it points at.
	 */
	void
	build_carrier_quad(XrCompositionLayerQuad &quad) const
	{
		XrPosef pose{};
		pose.orientation.w = 1.0f;
		// Slightly nearer than the panel so the desktop and its pointer win the depth
		// comparison without a visible parallax gap.
		pose.position.z = -screen_distance_m.load() + kCarrierOffsetM;
		pose.position.y = kVerticalOffsetM;

		quad.layerFlags = 0;
		quad.space = app_space;
		quad.eyeVisibility = XR_EYE_VISIBILITY_BOTH;
		quad.subImage.swapchain = carrier_swapchain;
		quad.subImage.imageRect.offset = {0, 0};
		quad.subImage.imageRect.extent = {carrier_width.load(), carrier_height.load()};
		quad.subImage.imageArrayIndex = 0;
		quad.pose = pose;
		quad.size = {screen_width_m.load(), screen_height_m.load()};
	}

	void
	teardown()
	{
		if (carrier_surface_texture != nullptr) {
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
				env->DeleteGlobalRef(carrier_surface_texture);
			}
			carrier_surface_texture = nullptr;
			if (attached) {
				vm->DetachCurrentThread();
			}
		}
		if (carrier_texture.load() != 0) {
			GLuint texture = carrier_texture.exchange(0);
			glDeleteTextures(1, &texture);
		}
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
		if (carrier_swapchain != XR_NULL_HANDLE) {
			xrDestroySwapchain(carrier_swapchain);
			carrier_swapchain = XR_NULL_HANDLE;
		}
		for (int eye = 0; eye < 2; ++eye) {
			if (eye_swapchain[eye] != XR_NULL_HANDLE) {
				xrDestroySwapchain(eye_swapchain[eye]);
				eye_swapchain[eye] = XR_NULL_HANDLE;
			}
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
	jobject carrier_surface_texture = nullptr;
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
	std::atomic<GLuint> carrier_texture{0};
	std::atomic<bool> carrier_visible{false};
	std::atomic<int> carrier_width{0};
	std::atomic<int> carrier_height{0};
	int64_t swapchain_format = 0;
	/** Per-eye render target size; the runtime recommends these from the panel. */
	std::atomic<int> eye_width[2] = {{0}, {0}};
	std::atomic<int> eye_height[2] = {{0}, {0}};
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
	/** Set by the UI thread; the render thread creates the overlay texture. */
	std::atomic<bool> carrier_requested{false};

	// Near/far bounds for the projection matrix. The panel sits at 1.2-4 m, so a
	// narrow range keeps depth precision high without clipping the screen.
	static constexpr float kNearZ = 0.05f;
	static constexpr float kFarZ = 100.0f;
	/** How far in front of the panel the desktop overlay sits, in metres. */
	static constexpr float kCarrierOffsetM = 0.01f;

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
	XrSwapchain eye_swapchain[2] = {XR_NULL_HANDLE, XR_NULL_HANDLE};
	XrSwapchain carrier_swapchain = XR_NULL_HANDLE;
	std::vector<GLuint> carrier_images;
	XrReferenceSpaceType reference_space_type = XR_REFERENCE_SPACE_TYPE_LOCAL;
	std::vector<GLuint> eye_textures[2];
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
	GLint uniform_mvp = -1;

	// The reported size is only valid once init_swapchain ran.
	std::atomic<bool> size_valid{false};
};

std::mutex g_client_mutex;
std::unique_ptr<GlassesClient> g_client;

GlassesClient *
current_client()
{
	return g_client.get();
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
	std::lock_guard<std::mutex> lock(g_client_mutex);
	if (g_client != nullptr) {
		set_error("an OpenXR glasses session is already running");
		return 0;
	}
	auto client = std::make_unique<GlassesClient>();
	client->set_requested_size(width, height);
	if (!client->start(env, activity)) {
		client->stop();
		return 0;
	}
	g_client = std::move(client);
	return 1;
}

JNIEXPORT void JNICALL
Java_com_armyja_boxscreen_OpenXrGlasses_nativeStop(JNIEnv *, jclass, jlong)
{
	std::unique_ptr<GlassesClient> client;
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
	GlassesClient *client = current_client();
	return client == nullptr ? 0 : static_cast<jint>(client->source_texture_id());
}

JNIEXPORT jobject JNICALL
Java_com_armyja_boxscreen_OpenXrGlasses_nativeSurfaceTexture(JNIEnv *env, jclass, jlong)
{
	GlassesClient *client = current_client();
	jobject texture = client == nullptr ? nullptr : client->surface_texture_ref();
	return texture == nullptr ? nullptr : env->NewLocalRef(texture);
}

JNIEXPORT jobject JNICALL
Java_com_armyja_boxscreen_OpenXrGlasses_nativeCarrierSurfaceTexture(JNIEnv *env, jclass, jlong)
{
	GlassesClient *client = current_client();
	if (client == nullptr) return nullptr;
	return client->request_carrier_texture(env);
}

JNIEXPORT void JNICALL
Java_com_armyja_boxscreen_OpenXrGlasses_nativeSetCarrierVisible(JNIEnv *, jclass, jlong, jboolean visible)
{
	GlassesClient *client = current_client();
	if (client != nullptr) {
		client->set_carrier_visible(visible == JNI_TRUE);
	}
}

JNIEXPORT void JNICALL
Java_com_armyja_boxscreen_OpenXrGlasses_nativeSetScreen(JNIEnv *, jclass, jlong, jfloat aspect_ratio,
                                                        jfloat distance_m, jfloat horizontal_fov_deg,
                                                        jfloat yaw_deg)
{
	GlassesClient *client = current_client();
	if (client != nullptr) {
		client->set_screen(aspect_ratio, distance_m, horizontal_fov_deg, yaw_deg);
	}
}

JNIEXPORT void JNICALL
Java_com_armyja_boxscreen_OpenXrGlasses_nativeRecenter(JNIEnv *, jclass, jlong)
{
	GlassesClient *client = current_client();
	if (client != nullptr) {
		client->request_recenter();
	}
}

JNIEXPORT jfloatArray JNICALL
Java_com_armyja_boxscreen_OpenXrGlasses_nativeScreenGeometry(JNIEnv *env, jclass, jlong)
{
	jfloatArray out = env->NewFloatArray(4);
	if (out == nullptr) {
		return nullptr;
	}
	jfloat values[4] = {0.0f, 0.0f, 0.0f, 0.0f};
	GlassesClient *client = current_client();
	if (client != nullptr) {
		client->screen_geometry(values);
	}
	env->SetFloatArrayRegion(out, 0, 4, values);
	return out;
}

JNIEXPORT jstring JNICALL
Java_com_armyja_boxscreen_OpenXrGlasses_nativeStats(JNIEnv *env, jclass, jlong)
{
	GlassesClient *client = current_client();
	const std::string text = client == nullptr ? std::string("state=STOPPED") : client->stats();
	return env->NewStringUTF(text.c_str());
}

JNIEXPORT jstring JNICALL
Java_com_armyja_boxscreen_OpenXrGlasses_nativeLastError(JNIEnv *env, jclass)
{
	return env->NewStringUTF(get_error().c_str());
}

} // extern "C"
