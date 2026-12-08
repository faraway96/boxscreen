# BoxScreen × 华为 VR Glass CV10 改造方案（详细）

日期：2026-12-08 · 状态：代码已落地，未设备编译验证
涉及仓库：`boxscreen`（armyja/boxscreen v1.0.26，MIT）、`Monado_CV10`（RayforLoy/Monado_CV10，GPL-3.0/BSL）

---

## 1. 背景与目标

**目标**：让 BoxScreen（"安卓盒子"——应用独立跑在虚拟屏、鼠标优先、分屏多任务）的画面进入华为 VR Glass CV10，手机可合盖熄屏，眼镜里获得一块世界锁定的虚拟大屏。

**硬件现实**：CV10 是哑外设（双目 1600×1600 LCD@90Hz + USB IMU，无计算/无生态），手机是计算主机。CV10 必须借 OpenXR/Android 生态，Monado CV10 是其 OpenXR 运行时。

**约束**：不牺牲功能/正确性/稳定性/可维护性；优先不改 Monado（内核纯净）。

---

## 2. 架构决策

### 2.1 终态模型（第一性原理）
```
L5 内容/应用      只依赖 OpenXR 标准
L4 体验/外壳      启动器/桌面/桥接客户端（复数、可替换）
L3 控制/捕获契约  通用、客户端无关、权限门控
L2 OpenXR 运行时  Monado CV10 核心（无头、标准、能力诚实）
L1 硬件抽象       CV10 USB/光学/IMU/面板/手柄协议
L0 硬件
```
原则：**机制在内核，策略在用户态；标准是北极星；内核无头无品牌；客户端无特权。**

### 2.2 三条候选路线对比
| 路线 | 思路 | Monado 改动 | 许可证 | 工程量 | 结论 |
| --- | --- | --- | --- | --- | --- |
| **Route 1** | BoxScreen 自任 OpenXR 客户端，推画面进 Monado | **零** | MIT 不变 | ~870 行增量 | **✅ 采用** |
| Route 2 | projector 光学引擎搬进 BoxScreen，直出 CV10 | 零 | GPL 污染 MIT ❌ | 中 | 否 |
| Route 3 | BoxScreen 机制搬进 projector | 零 | 干净 | 大（合并 16.5k+3.4k） | 否 |
| （旧）Monado 捕获 | Monado 建 desk 虚拟屏捕获 BoxScreen | 要（desk 特化） | — | 中 | 搁置（违背内核纯净） |

**采用 Route 1**：BoxScreen 成为标准 OpenXR 客户端（PiliPlus/hello_xr 先例），Monado 用发布版 rc.14 不动。只用核心投影层 + `XR_KHR_android_create_instance` + `XR_KHR_opengl_es_enable`（Monado 实测均支持，**无 quad/android_surface_swapchain 扩展依赖**）。

---

## 3. 改动总览

| 仓库/分支 | 性质 | 跟踪改动 | 新增 | 合计 |
| --- | --- | --- | --- | --- |
| **boxscreen** `feat/monado-desk-p1` | **Route 1（采用）** | +100/−1 | 770 行 | **~870 行** |
| Monado_CV10 `feat/boxscreen-desk-p1` | 旧捕获路线（搁置/可选） | +168/−12 | 397 行 | ~565 行 |

**BoxScreen 现有 16.5k 行应用桌面机制基本未动**——Route 1 是增量加显示后端。

---

## 4. 方案 A：BoxScreen Route 1（采用，详细）

### 4.1 数据流
```
应用 → BoxScreen 应用虚拟屏(Shizuku PrivilegedDisplayService)
     → backend.sourceSurface()（AImageReader 窗口）
     → AImage → AHardwareBuffer → EGLImage 零拷贝 → GL 外部纹理
     → 世界锁定四边形（每眼视图矩阵+投影）→ GLES 交换链(arraySize=2)
     → 核心投影层 XrCompositionLayerProjection
     → Monado CV10(未改) 畸变 + late-warp → CV10 SBS 3200×1600
```
眼镜模式绕过 Presentation/BufferedOutputView：应用虚拟屏直接渲染进后端源面。

### 4.2 新增 `app/src/main/cpp/xr_desk_backend.cpp`（632 行）
OpenXR 后端 + JNI，模块：
- **数学 helpers**：`Mat4` identity/mul/translation/scale；`mat4_view_inverse`（视图矩阵 = R^T + −R^T·t，四元数转置）；`mat4_projection`（由 XrFovf 正切构建透视矩阵）。
- **着色器**：顶点（aPos/aUv + uMvp）；片元（`samplerExternalOES` + `GL_OES_EGL_image_external_essl3`）。
- **`XrDeskBackend` 类**：
  - `init_xr`：枚举实例扩展，启用 android_create_instance + opengl_es_enable；`XrInstanceCreateInfoAndroidKHR`（VM+Activity）；xrCreateInstance；xrGetSystem（HMD）；枚举 stereo 视图配置。
  - `init_egl`：eglGetDisplay/Initialize/ChooseConfig（RGBA8+GLES3）/CreateContext（GLES3）/PbufferSurface/MakeCurrent；保存 `egl_config_`。
  - `init_source`：`AImageReader_new(1920,1080, RGBA_8888, GPU_SAMPLED_IMAGE|GPU_COLOR_OUTPUT, 3)`；getWindow → `source_window_`；建外部纹理。
  - `init_swapchain`：xrGetGraphicsRequirementsOpenGLESKHR；`XrGraphicsBindingOpenGLESAndroidKHR`（display/config/context）；xrCreateSession；LOCAL 参考空间；枚举交换链格式（GL_RGBA8/GL_SRGB8_ALPHA8）；建交换链（**arraySize=2**，推荐分辨率）；枚举交换链图像。
  - `init_gl`：编译/链接程序；四边形 VAO/VBO（pos+uv）；FBO。
  - `run()`：AttachCurrentThread；xrBeginSession；帧循环 xrWaitFrame/BeginFrame → 轮询会话事件（STOPPING/EXITING/LOSS_PENDING）→ render_frame → xrEndFrame；xrEndSession；Detach。
  - `render_frame`：xrLocateViews（2 眼位姿+fov）；AImageReader_acquireLatestImage → AImage_getHardwareBuffer → eglGetNativeClientBufferANDROID → eglCreateImageKHR(EGL_NATIVE_BUFFER_ANDROID) → glEGLImageTargetTexture2DOES；每眼 `glFramebufferTextureLayer`（数组纹理按眼附着）→ 视图×投影×模型 MVP → 画四边形；构建投影层 → xrEndFrame。
  - `set_screen`：距离/宽/高/高度偏移/yaw 偏移（线程安全）。
  - `teardown`：释放 EGLImage/AHardwareBuffer/AImageReader/窗口/交换链/空间/会话/实例/EGL。
- **JNI**（`JNI_FN` 宏 → `Java_com_armyja_boxscreen_OpenXrDeskBackend_*`）：nativeCreate/SourceSurface（ANativeWindow_toSurface）/Start/Stop/SetScreen/LastError/Destroy；JNI_OnLoad 存 JavaVM。

### 4.3 新增 `app/src/main/cpp/CMakeLists.txt`（17 行）
`find_package(openxr_loader REQUIRED CONFIG)`；`add_library(boxscreen_xr SHARED ...)`；C++17；链接 `openxr_loader::openxr_loader EGL GLESv3 android mediandk log`。

### 4.4 新增 `OpenXrDeskBackend.java`（63 行）
静态加载 `openxr_loader` + `boxscreen_xr`；封装 create/sourceSurface/start/stop/setScreen/lastError/destroy；7 个 native 方法与 JNI 对应。

### 4.5 新增 `GlassesSession.java`（58 行）
后端生命周期：start（create→sourceSurface→setScreen 默认 1.6m/1.6×0.9m→start）；isActive；stop（destroy）。P1 仅应用帧。

### 4.6 改 `MainActivity.java`（+82/−1）
- 字段：`glassesMode`/`glassesButton`/`glassesSession`；onCreate 读 `glasses_mode` pref。
- UI：控制卡加"眼镜模式：开/关"按钮 → `setGlassesMode(!glassesMode)`。
- `setGlassesMode(true)`：建 GlassesSession.start；失败回退+提示（确认 Broker 选 Monado）；停 Presentation；displayService 已绑→`createGlassesVirtualDisplay()`，否则 startPending+bindShizukuService。
- `setGlassesMode(false)`：releaseDisplay + glassesSession.stop。
- `createGlassesVirtualDisplay()`：surface=backend.sourceSurface()；`displayService.createDisplay("BoxScreen",1920,1080,dpi,surface,...)`；鼠标路由+launchPendingApp。
- 服务连接回调：startPending 时 glassesMode→createGlassesVirtualDisplay，否则 showExternalOutput。
- `findExternalDisplay()` 恢复原样（Route 1 不依赖外显发现）。

### 4.7 改 `app/build.gradle`（+19）
`buildFeatures { prefab true }`；`ndk { abiFilters 'arm64-v8a' }`；`externalNativeBuild { cmake { cppFlags '-std=c++17'; arguments '-DANDROID_STL=c++_shared' } }`；android.externalNativeBuild.cmake（path/version 3.22.1）；依赖 `org.khronos.openxr:openxr_loader:1.1.43`（Apache-2.0，prefab 提供头文件+so）。

---

## 5. 方案 B：Monado desk 捕获（搁置/可选，详细）

> 旧路线：Monado 建公共 desk 虚拟屏捕获 BoxScreen 桌面。**已被 Route 1 取代**（违背内核纯净），代码保留作通用能力参考，可回退。已去品牌化（BoxScreen→MonoDesk）。

### 5.1 改 `ICv10PocketXrDisplay.aidl`（+4）
`MODE_MONO_DESK=5`；`startDesk(in Surface, IBinder life, int w, int h, int dpi)=6`（既有事务号 1–5 不变）。

### 5.2 改 `Cv10PocketXrDisplayService.java`（+59）
`DESK_DISPLAY_NAME="Monado CV10 Desk"`；`startDesk()`（verifyCaller/Android14+/参数校验/单会话/Lease+linkToDeath/createDisplay，**不代拉活动**）；`createDisplay` 加 dpi 重载（旧签名委托 DENSITY_DPI）。

### 5.3 改 `Cv10PocketXrTransport.kt`（+53）
`startDesk()`：复用 Shizuku 绑定，调 service.startDesk。

### 5.4 改 `cv10_spatial_launcher.cpp`（+58/−12）
Launcher 加 `desk_mono` 成员+构造参数（desk_width/height）；捕获尺寸=桌面 W×H；渲染块单色全图 imageRect（双眼同图，`desk_mono?0:eye*rect_x`）；`run_launcher` 加 desk 参数；新 JNI `Cv10MonoDeskRenderer_nativeRun`；既有两 JNI 入口传 desk=0,0（**Pocket 路径逐字节等价**）。

### 5.5 新增 `Cv10MonoDeskRenderer.kt`（136）
克隆 Capture 的 JNI 方法签名（startCapture/startStreamCapture/updateCapture/latchCaptureTimestamp/stopCapture），去 CVP 姿态管道。

### 5.6 新增 `Cv10MonoDeskActivity.kt`（261）
分辨率/DPI/世界锁定/启停/回正 UI + Shizuku/USB 接线（**L3 外壳混入 L2，技术债**）。

### 5.7 改 `AndroidManifest.xml`（+6）
注册 desk 活动（exported=true）。

---

## 6. 构建与验证

### 6.1 构建（需 SDK/NDK 机器；本环境仅 JDK8 无法构建）
```sh
# BoxScreen Route 1
cd boxscreen && ./gradlew assembleDebug   # JDK17+SDK36+NDK+CMake3.22.1；loader 经 Maven prefab
# Monado（方案 B 才需）
./gradlew "-Pcv10Abi=arm64-v8a" "-Pcv10LauncherPreview=true" :src:xrt:targets:openxr_android:packageOutOfProcessDebug
```
Route 1 用 Monado 发布版 rc.14，无需构建 Monado。

### 6.2 真机验证
1. 装 Monado rc.14 + BoxScreen debug；Shizuku 授权两者；连眼镜，Broker 选 Monado CV10。
2. BoxScreen 开"眼镜模式"→ logcat `BoxScreen OpenXR desk backend created` → 应用虚拟屏建在后端源面 → 启动应用。
3. 眼镜见世界锁定画面；转头验 late-warp；物理鼠标/键盘注入照常。
4. 排障：`lastError()`（Broker/扩展/EGL）；AImageReader 格式/usage 实机微调。
5. 验收：镜片实拍文字清晰度、转头稳定性、输入延迟、长会话热/功耗。

### 6.3 已做的静态审查
视图矩阵转置、EGLConfig 非空、数组纹理 glFramebufferTextureLayer、eglDestroyImageKHR、JNI 7 方法匹配、括号平衡、Monado Pocket 路径未破坏（desk_mono=false 等价）。

---

## 7. 现状 · 限制 · 路线图

### 7.1 P1 现状
- 应用帧进眼镜（渲染通路）；**未设备编译验证**。
- 许可证干净：BoxScreen MIT（loader Apache-2.0，跨进程用 Monado 不链接 GPL）。

### 7.2 P1 限制
- **chrome 未进眼镜**（指针/状态栏/快捷面板是 Presentation 覆盖层，眼镜模式绕过）。
- **CF20 未支持**（后端纯渲染，0 个 OpenXR 动作）。
- 应用需支持副屏；屏幕几何默认 1.6m/1.6×0.9m。

### 7.3 路线图
| 期 | 内容 |
| --- | --- |
| **P2** | CF20→指针：后端建 OpenXR 动作集（khr/simple_controller，Monado 已重绑定 CF20）→ 读瞄准/按键 → 映射鼠标事件经 injectInputEvent 注入应用虚拟屏 + 眼镜画指针；chrome 合成进源面 |
| P2 | 全帧零拷贝优化、屏幕几何 UI、分辨率自适应 |
| P3 | 分屏三星路径、熄屏 90Hz 整合、应用启动器拉起 |
| 架构债 | 若保留方案 B：UX 外移（desk 活动→客户端）、契约通用化（抽公共 VD 助手+通用 ICv10CaptureDisplay） |

### 7.4 关联调研结论（详见调研报告.md）
- **6DoF**：走原厂定位套件（12d1:3a09），代码就绪但实时 6DoF 待验收；相机经 Camera2 外接 UVC，多数三星不暴露（需 libuvc 绕过）。
- **功耗**：100× 物理不可达（下限~1–2W）；静态 3–5×、活跃 1.3–1.6× 可行。
- **USB 免授权**：manifest 加 device_filter（4817:4222）才显示"一律允许"。
- **60Hz 边缘闪动**：会话高刷/熄屏 90Hz + CV10 pacesetter。

---

## 8. 风险与回退

| 风险 | 缓解/回退 |
| --- | --- |
| native 未编译，首帧/格式问题 | 紧贴标准范式；实机迭代；lastError 定位 |
| AImageReader 作 VD 输出面兼容性 | 格式/usage 实机调；备选 SurfaceTexture 路径 |
| 三星 MARs 冻结后端会话 | 电池不受限制；会话保活 |
| 应用拒绝副屏 | BoxScreen 既有行为，文档沿用 |
| 方案 B 内核污染 | Route 1 不依赖；Monado 分支可整体回退（git checkout） |

**回退**：BoxScreen `git checkout .` + 删新增文件即回 v1.0.26；Monado 分支独立，不影响发布版。

---

## 9. 关键代码索引

**BoxScreen Route 1**
- 后端：`app/src/main/cpp/xr_desk_backend.cpp`（XrDeskBackend::init_xr/init_egl/init_source/init_swapchain/render_frame）
- JNI 封装：`OpenXrDeskBackend.java`；生命周期：`GlassesSession.java`
- 接线：`MainActivity.java` setGlassesMode/createGlassesVirtualDisplay/服务回调
- 构建：`app/build.gradle` + `cpp/CMakeLists.txt`

**Monado desk（搁置）**
- 契约：`ICv10PocketXrDisplay.aidl` startDesk
- 服务：`Cv10PocketXrDisplayService.java` startDesk/DESK_DISPLAY_NAME
- native：`cv10_spatial_launcher.cpp` desk_mono + Cv10MonoDeskRenderer_nativeRun
- 渲染器/活动：`Cv10MonoDeskRenderer.kt` / `Cv10MonoDeskActivity.kt`

**交付物**
- 代码包：`boxscreen-route1.tar.gz`（已 WeLink 推送）
- 设计文档：`BoxScreen-P1-桥接设计.md`（§13 Route 1 实施）
- 调研：`调研报告.md`（15 节）
