source ~/.bashrc 

module use use.devel 
module load nvidia-hpc-sdk/25.11 ninja/1.13.2 cmake/4.3.3 
module list 



env="symmetrix"
export UV_LINK_MODE=copy
sh ./janus-install.sh $env

micromamba activate $env 
cd symmetrix/symmetrix

uv pip install --verbose . \
    --config-settings=cmake.define.CMAKE_BUILD_TYPE=Release \
    --config-settings=cmake.define.CMAKE_CXX_COMPILER="g++" \
    --config-settings=cmake.define.CMAKE_CXX_FLAGS="-march=native -ffast-math" \
    --config-settings=cmake.define.CMAKE_INTERPROCEDURAL_OPTIMIZATION=OFF \
    --config-settings=cmake.define.Kokkos_ENABLE_SERIAL=ON  \
    --config-settings=cmake.define.Kokkos_ENABLE_CUDA=ON  \
    --config-settings=cmake.define.Kokkos_ARCH_NATIVE=ON  \
    --config-settings=cmake.define.Kokkos_ENABLE_AGGRESSIVE_VECTORIZATION=ON  \
    --config-settings=cmake.define.SYMMETRIX_KOKKOS=ON  \
    --config-settings=cmake.define.Kokkos_ARCH_HOPPER90=ON  \
    --config-settings=cmake.define.CMAKE_CUDA_ARCHITECTURES=90  \
    --config-settings=cmake.define.CMAKE_CXX_SCAN_FOR_MODULES=OFF  \
    --config-settings=cmake.define.SYMMETRIX_SPHERICART_CUDA=ON 
