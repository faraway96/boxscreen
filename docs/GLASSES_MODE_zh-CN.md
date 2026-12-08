# 眼镜模式（BoxScreen × MONADO CV10）实现说明

本分支把 BoxScreen 改造成可以走 OpenXR 送画面到 HUAWEI VR Glass CV10 的应用。
目标是 **Galaxy Z Flip5**（无 DeX，但有 USB-C DP 视频输出）+ **MONADO CV10** 运行时。

---

## 1. 为什么这么做

原方案文档（`docs/USER_GUIDE_zh-CN.md`）描述的 Route 1 是对的：BoxScreen 当标准
OpenXR 客户端，Monado 一行不改。但文档里的代码并不存在——fork 相对上游只多了一份 md。

另外核对出两件影响实现选择的事实：

1. **Monado 的 IPC 客户端会用调用方传入的 JavaVM/Context**。`oxr_instance.c` 从
   `XrInstanceCreateInfoAndroidKHR` 取 `applicationVM`/`applicationActivity`，写进
   `xrt_instance_info.platform_info`，runtime 进程侧的 `android_instance_base_init`
   直接用它，拿不到才回落到自己的 globals。所以 `XR_KHR_android_create_instance`
   **跨进程成立**，这是整个方案的前提。
2. **Flip5 没有 DeX，但有 USB 视频输出**。眼镜插上后系统会枚举外显，但不会进入
   桌面模式。对眼镜模式反而是好事：我们本来就不需要 DeX。

---

## 2. 与文档方案的差异

| 环节 | 文档写法 | 本实现 | 原因 |
|---|---|---|---|
| 捕获源 | `AImageReader` → `AHardwareBuffer` → `eglCreateImageKHR` | `SurfaceTexture` + `GL_TEXTURE_EXTERNAL_OES` | 同样零拷贝，但省掉图像生命周期和 fence 管理；BoxScreen 的 `BufferedOutputView` 已是这套 |
| 合成层 | `XrCompositionLayerProjection`（逐眼矩阵） | `XrCompositionLayerQuad` + `XR_EYE_VISIBILITY_BOTH` | 投的是一块 2D 桌面，不是立体场景；双眼映射交给运行时 |
| 输入 | 文档 P2 | P1 已做 | `IDisplayService.injectInputEvent` 现成，见 §5 |

只用核心 OpenXR + `XR_KHR_android_create_instance` + `XR_KHR_opengl_es_enable`，
不依赖 Monado 私有扩展（`xrCv10ImportAndroidStreamImageMONADO` 只在 runtime 自带的
launcher 进程里可用，客户端够不着——IPC 的 `xrGetInstanceProcAddr` 不导出它）。

---

## 3. 数据流

```
虚拟屏（Shizuku VirtualDisplay）
  → Surface(ANativeWindow) ← SurfaceTexture（在 OpenXR 的 EGL 上下文里创建）
  → GL_TEXTURE_EXTERNAL_OES 外部纹理
  → 全屏四边形绘制到 XR swapchain image
  → XrCompositionLayerQuad（世界锁定）
  → Monado CV10：畸变 + late-warp → CV10 双目 3200×1600
```

关键点：`SurfaceTexture` **必须在持有 GL 上下文的线程上构造**（`nativeInitSourceTexture`
在渲染线程里 new），否则外部纹理绑不上。所以 Surface 由 native 造好再交给 Java，
而不是 Java 造好传进去。

---

## 4. 屏幕几何（"合理的视线距离"）

不是写死米数，而是由**虚拟屏宽高比 + 观看距离 + 张角**推导：

```
width  = 2 * distance * tan(fov / 2)
height = width / aspect
```

| 参数 | 范围 | 默认 | 依据 |
|---|---|---|---|
| 观看距离 | 1.2 – 4.0 m | 2.0 m | ISO 9241-303 建议桌面 35"–40"；<1.2 m 扫视困难，>4 m 时每眼 2240×2240 撑不住可读字号 |
| 水平张角 | 28° – 45° | 38° | Vision Pro / Quest 桌面默认区间 |
| 纵向偏移 | 固定 | −0.04 m | 视线通常落在画面上方 1/3，略低于视平线更舒适 |

clamp 在 native 侧做，UI 滑杆只负责传意图值。

**回正**：`xrLocateSpace(VIEW, app_space)` 取头部相对 app space 的位姿，用四元数合成
`app_in_local * head_in_app` 重建 reference space。位置和朝向必须一起算，只转朝向
会导致"转头再回来画面偏到一边"。3DoF 运行时位姿未就绪时（`XR_SPACE_LOCATION_POSITION_VALID_BIT`）
跳过，不报错。

---

## 5. 输入

眼镜模式没有 `Presentation`，也就没有 `MousePointerView` 画光标。改为：

- **手机屏幕当触控板**：`GlassesTrackpad` 透明覆盖层，相对位移缩放成虚拟屏内的归一化坐标，
  轻点 = 点击
- **物理鼠标**：hover 的 `AXIS_RELATIVE_X/Y`、滚轮、主键按下/抬起都走同一路径
- 统一经 `IDisplayService.injectInputEvent(event, virtualDisplayId)` 注入，
  `MotionEvent` 用 `PointerCoords.setAxisValue` 描述滚轮（`MotionEvent` 没有公开的 axis setter）

---

## 6. CV10 开屏

Samsung 主机上眼镜可能已经枚举成 `HUAWEIAV03` 且有合法外显模式，但镜片是黑的。
`Cv10Panel` 走眼镜的 PCUI 串口（接口 0，类/子类/协议 `ff/13/12`，bulk OUT `0x01`
/ bulk IN `0x81`）发 AT 命令，与原厂服务 `AT^SWITCHSCREEN=1` 路径一致：

```
AT^DEVMODEL?        → 校验确实是 CV10
AT^SWVER
AT^SWITCHSCREEN=1   → 开屏
```

必须先校验身份再发开屏指令，避免对别的 USB 设备发命令。

---

## 7. 构建

### GitHub Actions（推荐）

`.github/workflows/build.yml` 在 push 时自动跑：JDK 17 + SDK 36 + Build Tools 36.0.0
+ NDK 27.0.12077973 + CMake 3.22.1，产出 `boxscreen-glasses-debug` artifact。

### 本地

```bash
./gradlew :app:assembleDebug
# 输出 app/build/outputs/apk/debug/app-debug.apk
```

需要 JDK 17+、SDK 36、NDK 27.0.12077973、CMake 3.22.1。
OpenXR loader 通过 `org.khronos.openxr:openxr_loader_for_android:1.1.49` 的 prefab 引入，
不 vendor 任何头文件或 so。

---

## 8. 实机验收

1. 手机装 **MONADO CV10**（`org.cv10.monado.out_of_process.launcher_preview`）与 Brocer
2. Shizuku 授权两者；眼镜接上，授权 USB
3. Broker 里选 **Monado CV10**
4. 装本 APK → 打开 BoxScreen → 点「眼镜模式：关」→ 变「眼镜模式：开」
5. 状态行显示 `state=FOCUSED ... fps=xx` 表示会话正常
6. 镜片应看到一块世界锁定的桌面；转头发觉画面跟随头部转动
7. 用下面的命令定位问题：

```bash
adb logcat -s BoxScreenXR BoxScreenCV10 BoxScreen
```

关键日志：
- `runtime instance extensions:` — 看 `XR_KHR_android_create_instance`、
  `XR_KHR_opengl_es_enable` 是否都在
- `system name=... maxSwapchain=...` — 确认拿到 HMD
- `glasses session ready, source texture N` — 会话就绪
- `session state -> FOCUSED` — 进入聚焦
- `screen geometry: ...` — 几何生效

### 若镜片黑屏

先确认手机端截图有画面（说明虚拟屏在跑），再分别查：
- 系统是否枚举到 CV10 → `adb shell dumpsys display`
- 眼镜开屏命令是否应答 → 触发一次，看 `BoxScreenCV10` 日志
- 会话是否 `FOCUSED`

---

## 9. 已知限制

- **P1 只做"应用帧进眼镜"**：快捷面板、状态栏、BoxScreen 自己的 UI 都还在手机屏上，
  不在镜内。原因是没有 `Presentation`，那些都是它的覆盖层。
- **3DoF**：依赖 Monado CV10 提供的运行时装姿。6DoF 需要原厂定位套件。
- **CF20 未接**：手柄射线需要 OpenXR Action（`XR_EXT_palm_pose` 等），P1 未做；
  目前只有触控板 + 物理鼠标。
- **未实机验证**：本分支的 Java 侧已用 javac 17 全量编译通过，C++ 侧已用 clang
  `-fsyntax-only -Wall` 检查通过，但**都还没有在真机上跑过**。

---

## 10. 文件索引

| 文件 | 作用 |
|---|---|
| `app/src/main/cpp/xr_glasses.cpp` | OpenXR 客户端：实例/EGL/会话/交换链/帧循环/四边形/回正 |
| `app/src/main/cpp/CMakeLists.txt` | prefab OpenXR loader 接入 |
| `app/src/main/java/.../OpenXrGlasses.java` | 会话生命周期 + 输出 Surface |
| `app/src/main/java/.../Cv10Panel.java` | CV10 PCUI 开屏 |
| `app/src/main/java/.../MainActivity.java` | 眼镜模式开关、虚拟屏改指向、`GlassesTrackpad`、几何滑杆 |
| `.github/workflows/build.yml` | CI 出包 |
