set -e
export DEBIAN_FRONTEND=noninteractive
apt-get update -qq && apt-get install -y -qq git cmake build-essential ca-certificates file >/dev/null
git clone -q https://github.com/ggml-org/whisper.cpp /src && cd /src && git checkout -q --detach d1be6fde11ac6e0407606b4e42fe72d34add8037
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DGGML_NATIVE=OFF -DGGML_CPU_ARM_ARCH=armv8-a+crc -DBUILD_SHARED_LIBS=OFF \
  -DWHISPER_BUILD_TESTS=OFF -DWHISPER_SDL2=OFF -DGGML_METAL=OFF \
  -DCMAKE_C_FLAGS=-mtune=cortex-a72 -DCMAKE_CXX_FLAGS=-mtune=cortex-a72 -DCMAKE_EXE_LINKER_FLAGS=-static -DOpenMP_gomp_LIBRARY=/usr/lib/gcc/aarch64-linux-gnu/12/libgomp.a > /out/build.log 2>&1
cmake --build build --target whisper-cli -j 8 >> /out/build.log 2>&1
cp build/bin/whisper-cli /out/whisper-cli-aarch64-static
grep -E '^(CMAKE_BUILD_TYPE|GGML_NATIVE|GGML_OPENMP|GGML_CPU_ARM_ARCH|BUILD_SHARED_LIBS|CMAKE_C_FLAGS|CMAKE_EXE_LINKER_FLAGS):' build/CMakeCache.txt > /out/cmake_flags.txt
gcc --version | head -1 >> /out/cmake_flags.txt
file /out/whisper-cli-aarch64-static
