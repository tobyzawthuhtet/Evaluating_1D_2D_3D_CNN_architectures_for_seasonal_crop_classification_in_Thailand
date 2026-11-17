# Source after `conda activate <env>` in every JUNO job (also installed into the env's activate.d).
# torch wheels resolve libstdc++ from the system (too old for the env's GDAL): put the env's lib first.
export LD_LIBRARY_PATH="$CONDA_PREFIX/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
# JUNO GPU driver supports only CUDA 11.6; torch is cu121 -> CUDA 12.2 forward-compatibility libcuda (A100).
[ -d /juno/opt/nvidia/cuda/12.2/compat ] && export LD_LIBRARY_PATH="/juno/opt/nvidia/cuda/12.2/compat:$LD_LIBRARY_PATH"
export MLFLOW_ALLOW_FILE_STORE=true
