
source ~/.bashrc

# safe versions for various things
py_ver=3.14
cueq_ver=0.14.0
torch_ver=2.15.0
cuda=cu130

env_name=${1:-janus}
[ -n "$CONDA_DEFAULT_ENV" ] && micromamba deactivate 

p=$(micromamba info -n "$env_name" 2>/dev/null | awk '/location/ {print $4}' || true)
echo "found $p"

[ -d $p ] && rm -rf $p 

micromamba env remove -y -n $env_name
micromamba create -n $env_name
micromamba activate $env_name


micromamba install -y python==$py_ver uv -c conda-forge

uv pip install 'janus-core[mace,visualisation]@git+https://github.com/stfc/janus-core.git' 

uv pip install git+https://github.com/ACEsuit/mace.git@main
uv pip install graph_longrange==0.4.4
uv pip install -U torch==$torch_ver torchvision 


# cuda speed up for mace
uv pip install cuequivariance==$cueq_ver cuequivariance-torch==$cueq_ver cuequivariance-ops-torch-${cuda:0:4}==$cueq_ver

# faster dispersion if needed on cuda
uv  pip install -U git+https://github.com/CheukHinHoJerry/torch-dftd.git
uv  pip install scikit-learn altair fpsample vl-convert-python lavello_mlips
