# BoxScreen glasses-mode OpenXR client.
#
# The OpenXR loader arrives through the prefab build of
# org.khronos.openxr:openxr_loader_for_android, which exports the
# OpenXR::openxr_loader and OpenXR::headers CMake targets.
cmake_minimum_required(VERSION 3.22.1)

project(boxscreen_xr LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# The AAR declares its prefab package as "OpenXR" (module "openxr_loader"), which is
# what AGP puts on the CMake search path. The imported targets are OpenXR::headers
# and OpenXR::openxr_loader.
find_package(OpenXR REQUIRED CONFIG)

add_library(boxscreen_xr SHARED xr_glasses.cpp)

target_compile_definitions(boxscreen_xr PRIVATE XR_USE_PLATFORM_ANDROID
                                            XR_USE_GRAPHICS_API_OPENGL_ES)

target_link_libraries(boxscreen_xr
        PRIVATE
        OpenXR::openxr_loader
        OpenXR::headers
        EGL
        GLESv3
        android
        log)

# Android 15+ devices can run with 16 KB memory pages, and the platform refuses to
# load a library whose LOAD segments are only 4 KB aligned. Without this the system
# shows an "app is not 16 KB compatible" dialog and the OpenXR client fails to load.
target_link_options(boxscreen_xr PRIVATE
        "-Wl,-z,max-page-size=16384"
        "-Wl,-z,common-page-size=16384")
