package com.armyja.boxscreen;

import android.app.Activity;
import android.graphics.SurfaceTexture;
import android.util.Log;
import android.view.Surface;

/**
 * Thin Java wrapper around the native BoxScreen OpenXR client.
 *
 * <p>The native side owns an EGL context that the MONADO CV10 runtime uses for its
 * swapchain. It also creates the {@link SurfaceTexture} the virtual display renders
 * into, because a SurfaceTexture must be constructed on the thread where its GL
 * texture is current. {@link #sourceSurface()} therefore hands out a Surface backed
 * by the texture that lives inside the OpenXR EGL context, which keeps the capture
 * path zero-copy.
 */
final class OpenXrGlasses {
    private static final String TAG = "BoxScreenXR";

    static {
        System.loadLibrary("openxr_loader");
        System.loadLibrary("boxscreen_xr");
    }

    private static final OpenXrGlasses INSTANCE = new OpenXrGlasses();

    static OpenXrGlasses get() {
        return INSTANCE;
    }

    private long handle;
    private Surface sourceSurface;
    private SurfaceTexture sourceTexture;

    private OpenXrGlasses() { }

    synchronized boolean isRunning() {
        return handle != 0L;
    }

    /**
     * Starts the OpenXR session. {@code width} and {@code height} are the virtual
     * display size that will be rendered into the world-locked quad.
     */
    synchronized boolean start(Activity activity, int width, int height) {
        if (handle != 0L) return true;
        long started;
        try {
            started = nativeStart(activity, width, height);
        } catch (Throwable t) {
            Log.e(TAG, "nativeStart failed", t);
            lastErrorInternal = String.valueOf(t);
            return false;
        }
        if (started == 0L) {
            lastErrorInternal = nativeLastError();
            Log.e(TAG, "glasses session start failed: " + lastErrorInternal);
            return false;
        }
        handle = started;
        lastWidth = width;
        lastHeight = height;

        SurfaceTexture texture = nativeSurfaceTexture(handle);
        if (texture == null) {
            lastErrorInternal = "OpenXR client did not publish a SurfaceTexture";
            nativeStop(handle);
            handle = 0L;
            return false;
        }
        sourceTexture = texture;
        texture.setDefaultBufferSize(width, height);
        sourceSurface = new Surface(texture);
        Log.i(TAG, "glasses session started, source surface " + width + "x" + height);
        return true;
    }

    /** Surface the virtual display must render into. Null when the session is down. */
    synchronized Surface sourceSurface() {
        return sourceSurface;
    }

    synchronized int sourceWidth() {
        return lastWidth;
    }

    synchronized int sourceHeight() {
        return lastHeight;
    }

    /**
     * Places the world-locked screen.
     *
     * <p>The native side clamps the arguments to human-factors bounds and derives the
     * physical size from the display aspect ratio, so callers pass the virtual display
     * aspect plus a comfortable viewing distance and subtended angle instead of a
     * hard-coded metre size.
     *
     * @param aspectRatio      virtual display width / height
     * @param distanceMetres   viewing distance, clamped to 1.2-4.0 m
     * @param horizontalFovDeg subtended horizontal angle, clamped to 28-45 degrees
     * @param yawDegrees       yaw offset, for placing the panel off to one side
     */
    synchronized void setScreen(float aspectRatio, float distanceMetres, float horizontalFovDeg,
                                float yawDegrees) {
        if (handle == 0L) return;
        nativeSetScreen(handle, aspectRatio, distanceMetres, horizontalFovDeg, yawDegrees);
    }

    /** Re-centres the panel on the current head direction. */
    synchronized void recenter() {
        if (handle == 0L) return;
        nativeRecenter(handle);
    }

    /** @return {width, height, distance, horizontalFov} after clamping, or null. */
    synchronized float[] screenGeometry() {
        if (handle == 0L) return null;
        return nativeScreenGeometry(handle);
    }

    synchronized String stats() {
        if (handle == 0L) return "state=STOPPED";
        return nativeStats(handle);
    }

    synchronized String lastError() {
        if (handle == 0L) return lastErrorInternal == null ? "" : lastErrorInternal;
        String reported = nativeLastError();
        return reported == null || reported.isEmpty()
                ? (lastErrorInternal == null ? "" : lastErrorInternal)
                : reported;
    }

    synchronized void stop() {
        if (handle == 0L) {
            releaseSurfaces();
            return;
        }
        try {
            nativeStop(handle);
        } catch (Throwable t) {
            Log.w(TAG, "nativeStop failed", t);
        }
        handle = 0L;
        releaseSurfaces();
        Log.i(TAG, "glasses session stopped");
    }

    private void releaseSurfaces() {
        if (sourceSurface != null) {
            try { sourceSurface.release(); } catch (RuntimeException ignored) { }
            sourceSurface = null;
        }
        if (sourceTexture != null) {
            try { sourceTexture.release(); } catch (RuntimeException ignored) { }
            sourceTexture = null;
        }
    }

    private String lastErrorInternal;
    private int lastWidth;
    private int lastHeight;

    private static native long nativeStart(Activity activity, int width, int height);
    private static native void nativeStop(long handle);
    private static native SurfaceTexture nativeSurfaceTexture(long handle);
    private static native void nativeSetScreen(long handle, float aspectRatio, float distanceMetres,
                                               float horizontalFovDeg, float yawDegrees);
    private static native void nativeRecenter(long handle);
    /**
     * Last sampled state of the CV10 remotes, as
     * {u, v, visible, click, back, menu, ...reserved}.
     *
     * <p>u/v are panel-normalised (0..1); click/back/menu are one-frame edges. The
     * values come from the OpenXR action set, so they arrive whether the wearer is
     * using the phone-as-controller overlay, a Bluetooth CF20 or a gamepad. Returns
     * null before the session publishes its first frame.
     */
    synchronized float[] pointerState() {
        // Must hold the same monitor as stop(): nativeStop tears the session down on
        // the render thread, so reinterpreting a handle that stop() has already
        // cleared would read freed memory.
        if (handle == 0L) return null;
        try {
            return nativePointerState(handle);
        } catch (RuntimeException e) {
            Log.w(TAG, "pointerState failed", e);
            return null;
        }
    }

    private static native float[] nativePointerState(long handle);
    private static native float[] nativeScreenGeometry(long handle);
    private static native String nativeStats(long handle);
    private static native String nativeLastError();
}
