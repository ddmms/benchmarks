
module use use.devel
module load nvidia-hpc-sdk/25.11 ninja/1.13.2 cmake/4.3.3 

module list 

script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
base=$PWD
lammps=$base/lammps
build=$base/build-symmetrix-gpu
install="${INSTALL_DIR:-${LMP_DIR:-$base/lammps-symmetrix-gpu}}"
if [[ "$install" != /* ]]; then
  install="$PWD/$install"
fi
symmetrix=$base/symmetrix

if [[ ! -d $lammps ]]; then
  pushd $base
  # git clone -b release https://github.com/lammps/lammps
  git clone -b develop https://github.com/lammps/lammps
  popd
fi 

if [[ ! -d $symmetrix ]]; then 
  pushd $base
  git clone --recursive https://github.com/wcwitt/symmetrix
  popd
fi

  pushd $symmetrix/pair_symmetrix
  ./install.sh $lammps
  popd 


rm -rf $build
rm -rf $install


# build lammps
cmake \
    -B $build -G Ninja \
    -D CMAKE_BUILD_TYPE=Release \
    -D CMAKE_CXX_STANDARD=20 \
    -D CMAKE_CXX_STANDARD_REQUIRED=ON \
    -D CMAKE_CXX_FLAGS="${CMAKE_CXX_FLAGS} -march=native -ffast-math" \
    -D CMAKE_CXX_COMPILER=g++ -D CMAKE_C_COMPILER=gcc \
    -D BUILD_SHARED_LIBS=ON \
    -D PKG_KOKKOS=ON \
    -D PKG_KSPACE=ON \
    -D FFT_KOKKOS=CUFFT \
    -D Kokkos_ENABLE_SERIAL=ON \
    -D Kokkos_ENABLE_OPENMP=ON \
    -D BUILD_OMP=ON \
    -D BUILD_MPI=ON \
    -D SYMMETRIX_KOKKOS=ON \
    -D Kokkos_ENABLE_CUDA=ON \
    -D Kokkos_ARCH_HOPPER90=ON \
    -D CMAKE_CUDA_ARCHITECTURES=90 \
    -D SYMMETRIX_SPHERICART_CUDA=ON \
    -D Kokkos_ENABLE_CUDA_UVM=no \
    -D PKG_EXTRA-FIX=yes \
    -D PKG_EXTRA-PAIR=yes \
    -D PKG_MC=yes \
    -D PKG_EXTRA-DUMP=yes \
    -D PKG_MOLECULE=yes \
    -D Kokkos_ARCH_NATIVE=ON \
    -D Kokkos_ENABLE_AGGRESSIVE_VECTORIZATION=ON \
    -S $lammps/cmake \
    -D CMAKE_INSTALL_PREFIX=$install 2>&1 | tee  cmake.log

cmake --build $build -j$1 
cmake --install $build 
printf '%s\n' "$install" > "$script_dir/.lammps-install-dir"
echo "Installed LAMMPS to: $install"
