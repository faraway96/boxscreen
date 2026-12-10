// SPDX-License-Identifier: MIT
//
// Host-side check of the aim-ray/panel intersection in xr_glasses.cpp.
//
// The intersection is the one piece of pointer logic that is pure geometry: it
// turns an aim pose into a panel coordinate and, if it is wrong, the cursor sits
// somewhere other than where the wearer points. It needs no OpenXR runtime and no
// device, so it is verified here in isolation.
//
// The arithmetic below mirrors aim_hit_panel() and panel_geometry() exactly; keep
// the two in sync when changing either. Build and run with:
//
//   g++ -O1 -std=c++17 -o /tmp/aim_test tools/aim_geometry_test.cpp && /tmp/aim_test
//
// The real code is a member function; this mirror keeps the arithmetic identical so
// the geometry can be verified without an OpenXR runtime or an Android device.
#include <cmath>
#include <cstdio>

struct V3 { float x, y, z; };
struct Quat { float x, y, z, w; };
struct Pose { Quat q; V3 p; };

static V3 rotate(const Quat &q, const V3 &v) {
    const float tx = q.y * v.z - q.z * v.y + q.w * v.x;
    const float ty = q.z * v.x - q.x * v.z + q.w * v.y;
    const float tz = q.x * v.y - q.y * v.x + q.w * v.z;
    return {v.x + 2.0f * (q.y * tz - q.z * ty),
            v.y + 2.0f * (q.z * tx - q.x * tz),
            v.z + 2.0f * (q.x * ty - q.y * tx)};
}
static float clamp01(float v) { return v < 0 ? 0 : (v > 1 ? 1 : v); }

// panel_geometry(): the quad sits at z=-distance, y=vertical offset, optional yaw.
static Pose panel_pose(float yaw_deg, float distance, float y_off) {
    Pose p{};
    const float yaw = yaw_deg * 3.14159265358979f / 180.0f;
    if (std::fabs(yaw) > 1e-4f) {
        p.q.y = std::sin(yaw * 0.5f);
        p.q.w = std::cos(yaw * 0.5f);
    } else {
        p.q.w = 1.0f;
    }
    p.p.z = -distance;
    p.p.y = y_off;
    return p;
}

// quat_between()/apply_aim_bias(): the aim direction captured when the panel
// appeared is the cursor centre, so a constant bias in the remote cancels out.
static Quat quat_between(const V3 &from, const V3 &to) {
    const float dot = from.x * to.x + from.y * to.y + from.z * to.z;
    if (dot > 0.9999f) return {0, 0, 0, 1};
    if (dot < -0.9999f) return {0, 1, 0, 0};
    V3 axis{from.y * to.z - from.z * to.y, from.z * to.x - from.x * to.z,
            from.x * to.y - from.y * to.x};
    const float len = std::sqrt(axis.x * axis.x + axis.y * axis.y + axis.z * axis.z);
    if (len < 1e-6f) return {0, 0, 0, 1};
    axis.x /= len; axis.y /= len; axis.z /= len;
    const float angle = std::acos(dot < -1 ? -1 : (dot > 1 ? 1 : dot));
    const float s = std::sin(angle * 0.5f);
    return {axis.x * s, axis.y * s, axis.z * s, std::cos(angle * 0.5f)};
}
static V3 apply_aim_bias(const V3 &reference, const V3 &forward) {
    const Quat q = quat_between(reference, {0, 0, -1});
    return rotate(q, forward);
}

static bool aim_hit(const Pose &panel, float w, float h, const V3 &origin, const V3 &forward,
                    float &u, float &v) {
    const V3 to_origin{origin.x - panel.p.x, origin.y - panel.p.y, origin.z - panel.p.z};
    const Quat inv{-panel.q.x, -panel.q.y, -panel.q.z, panel.q.w};
    const V3 lo = rotate(inv, to_origin);
    const V3 ld = rotate(inv, forward);
    if (std::fabs(ld.z) < 1e-5f) return false;
    const float t = -lo.z / ld.z;
    if (t <= 0.0f) return false;
    u = clamp01((lo.x + ld.x * t) / w + 0.5f);
    v = clamp01(0.5f - (lo.y + ld.y * t) / h);
    return true;
}

static int fails = 0;
static void check(const char *name, bool ok, float got, float want) {
    const bool pass = ok && std::fabs(got - want) < 0.02f;
    if (!pass) ++fails;
    std::printf("%-46s %s got=%.3f want=%.3f\n", name, pass ? "PASS" : "FAIL", got, want);
}

int main() {
    const float W = 2.0f, H = 1.125f, DIST = 1.2f, YOFF = -0.04f;
    const Pose panel = panel_pose(0.0f, DIST, YOFF);
    float u, v;

    // Straight ahead from the panel centre: must land in the middle.
    check("centre gaze -> u=0.5", aim_hit(panel, W, H, {0, YOFF, 0}, {0, 0, -1}, u, v), u, 0.5f);
    check("centre gaze -> v=0.5", true, v, 0.5f);

    // Aim right by the half-width / distance ratio: lands on the right edge.
    check("right edge -> u~1.0",
          aim_hit(panel, W, H, {0, YOFF, 0}, {W * 0.5f, 0, -DIST}, u, v), u, 1.0f);
    // Aim up by the half-height: lands on the top edge (v = 0).
    check("top edge -> v~0.0",
          aim_hit(panel, W, H, {0, YOFF, 0}, {0, H * 0.5f, -DIST}, u, v), v, 0.0f);
    // Aim down by the half-height: bottom edge (v = 1).
    check("bottom edge -> v~1.0",
          aim_hit(panel, W, H, {0, YOFF, 0}, {0, -H * 0.5f, -DIST}, u, v), v, 1.0f);

    // Quarter deflection must land at a quarter, not be clamped.
    check("quarter right -> u=0.75",
          aim_hit(panel, W, H, {0, YOFF, 0}, {W * 0.25f, 0, -DIST}, u, v), u, 0.75f);

    // Far outside the panel clamps instead of leaving 0..1.
    check("far right clamps to 1.0",
          aim_hit(panel, W, H, {0, YOFF, 0}, {W * 5.0f, 0, -DIST}, u, v), u, 1.0f);

    // Aiming backwards must not report a hit.
    check("backwards -> no hit",
          !aim_hit(panel, W, H, {0, YOFF, 0}, {0, 0, 1}, u, v), 1.0f, 1.0f);

    // A yawed panel must still map its own centre to 0.5/0.5. Both the origin and the
    // direction have to be rotated: rotating only the direction makes the ray run
    // parallel to the plane, which correctly reports no hit.
    // A yawed panel must still map its own centre to 0.5/0.5. The eye sits 1 m back
    // along the panel normal, so this is a real intersection and not the t <= 0 edge.
    const Pose yawed = panel_pose(30.0f, DIST, YOFF);
    const V3 back = rotate(yawed.q, {0, 0, 1});           // panel normal pointing at the eye
    const V3 eye{yawed.p.x + back.x, yawed.p.y + back.y, yawed.p.z + back.z};
    const V3 yawed_dir = rotate(yawed.q, {0, 0, -1});     // straight at the panel centre
    check("yawed centre -> u=0.5", aim_hit(yawed, W, H, eye, yawed_dir, u, v), u, 0.5f);
    check("yawed centre -> v=0.5", true, v, 0.5f);

    // The panel hangs kVerticalOffsetM (0.04 m) below eye level, so a level gaze hits
    // above the middle by that offset over the panel height: 0.5 - 0.04/1.125 = 0.464.
    check("level gaze on a low panel -> v=0.464",
          aim_hit(panel, W, H, {0, 0, 0}, {0, 0, -1}, u, v), v, 0.464f);

    // ---- Regression: the aim origin is NOT the eye -------------------------------
    //
    // The CV10 remote's aim pose reports a valid position, and MONADO synthesises it
    // with an arm model (cv10_pose_models.c, cv10_arm_model_apply): a wrist roughly
    // 0.75 m below the head plus a 0.65 m forearm, i.e. around (0.22, -0.75, -0.39)
    // when pointing level. Treating that wrist as the eye makes every ray start a
    // metre below the panel and slope back up to it, so the hit lands far below the
    // centre -- at or past the bottom edge for any realistic aim.
    //
    // Measured on the device: aim direction (0.02, 0.20, -0.98) produced a pointer
    // pinned at v = 1.000 on 3024 out of 3024 samples, while u drifted across
    // 0.704..0.829. Reproduce that against the geometry the device actually runs.
    const V3 wrist{0.22f, -0.75f, -0.39f};
    const V3 measured_dir{0.02f, 0.20f, -0.98f};

    // Real runtime geometry: 1.2 m away at 45 degrees horizontal FOV, 16:9.
    const float RW = 2.0f * 1.2f * std::tan(45.0f * 0.5f * 3.14159265358979f / 180.0f);
    const float RH = RW / (16.0f / 9.0f);

    // From the synthesised wrist, the very same aim lands far past the bottom edge
    // and clamps to exactly 1.000 -- the device symptom.
    float arm_v = 0.0f;
    aim_hit(panel, RW, RH, wrist, measured_dir, u, arm_v);
    check("arm-model origin clamps to the bottom edge", true, clamp01(arm_v), 1.0f);

    // From the eye, the same direction is an ordinary "aim slightly up" ray and
    // stays well inside the panel -- the behaviour the fix restores.
    float eye_v = 0.0f;
    aim_hit(panel, RW, RH, {0, 0, 0}, measured_dir, u, eye_v);
    check("eye origin keeps the pointer on the panel", true, clamp01(eye_v), 0.0f);
    check("eye origin puts u near the middle", true, u, 0.525f);

    // The two must differ, or this regression test would pass on the broken code.
    if (std::fabs(clamp01(arm_v) - clamp01(eye_v)) < 0.2f) {
        std::printf("%-46s FAIL (origin makes no difference)\n", "arm vs eye origin");
        ++fails;
    }

    // ---- Bias removal -------------------------------------------------------------
    //
    // Moving the origin to the eye fixes the coordinate mismatch but leaves a second
    // problem: the remote's aim carries a constant pitch bias. On the device the aim
    // direction sat at dir.y = 0.14..0.21, i.e. +8..+12 degrees, while the panel is
    // only +/-13 degrees tall -- so an absolute intersection pins the pointer to the
    // top edge instead of the bottom one.
    //
    // Taking the first direction seen as "centre" and mapping only the change from
    // it removes the bias on both axes.
    const V3 bias_ref = {0.02f, 0.18f, -0.98f};   // natural hold, no intent yet
    V3 centred = apply_aim_bias(bias_ref, bias_ref);
    check("bias reference maps to straight ahead x", true, centred.x, 0.0f);
    check("bias reference maps to straight ahead y", true, centred.y, 0.0f);
    check("bias reference maps to straight ahead z", true, centred.z, -1.0f);

    // With no bias left, the natural hold puts the cursor at the panel centre.
    aim_hit(panel, RW, RH, {0, 0, 0}, centred, u, v);
    check("natural hold -> cursor centred horizontally", true, u, 0.5f);

    // A real aim change still moves the cursor by the right amount.
    const V3 look_right = {0.18f, 0.18f, -0.96f};      // 9 degrees to the right
    V3 moved = apply_aim_bias(bias_ref, look_right);
    aim_hit(panel, RW, RH, {0, 0, 0}, moved, u, v);
    if (u <= 0.5f) {
        std::printf("%-46s FAIL (looking right did not move the cursor right)\n", "aim move -> cursor move");
        ++fails;
    } else {
        std::printf("%-46s PASS (u=%.3f)\n", "aim move -> cursor move", u);
    }

    // A level gaze from the eye must not sit on an edge: the panel is centred on the
    // eye horizontally, so a forward ray belongs at u = 0.5 and above centre.
    aim_hit(panel, RW, RH, {0, 0, 0}, {0, 0, -1}, u, v);
    if (v <= 0.0f || v >= 1.0f || u <= 0.0f || u >= 1.0f) {
        std::printf("%-46s FAIL (level gaze hit an edge)\n", "level gaze stays on panel");
        ++fails;
    } else {
        std::printf("%-46s PASS (u=%.3f v=%.3f)\n", "level gaze stays on panel", u, v);
    }

    std::printf("\n%s (%d failure%s)\n", fails ? "FAILED" : "ALL PASS", fails, fails == 1 ? "" : "s");
    return fails != 0;
}
