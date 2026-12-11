source ~/.bashrc 

export SPACK_ROOT=/home/vol02/scarf562/playground/spack
module use $SPACK_ROOT/share/spack/modules/linux-rocky9-zen2
module use $SPACK_ROOT/share/spack/modules/linux-rocky9-x86_64
module load openmpi/5.0.10-gcc-15.3.0-3wz4drm openblas/0.3.34-gcc-15.3.0-q3k4xzk  
module load ninja/1.13.2-gcc-15.3.0-crsahqk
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
    --config-settings=cmake.define.Kokkos_ARCH_NATIVE=OFF  \
    --config-settings=cmake.define.Kokkos_ARCH_ZEN2=ON  \
    --config-settings=cmake.define.Kokkos_ENABLE_AGGRESSIVE_VECTORIZATION=ON  \
    --config-settings=cmake.define.SYMMETRIX_KOKKOS=ON  \
    --config-settings=cmake.define.Kokkos_ARCH_AMPERE80=ON  \
    --config-settings=cmake.define.CMAKE_CUDA_ARCHITECTURES=80  \
    --config-settings=cmake.define.CMAKE_CXX_SCAN_FOR_MODULES=OFF  \
    --config-settings=cmake.define.SYMMETRIX_SPHERICART_CUDA=ON 
