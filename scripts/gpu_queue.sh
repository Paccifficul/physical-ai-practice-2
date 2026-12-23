#!/usr/bin/env bash
set -Eeuo pipefail
cd "$(dirname "$0")/.."
out=results/gpu
mkdir -p "$out"
status() { echo "$*" > "$out/status.txt"; }
trap 'status "ERROR line $LINENO: $BASH_COMMAND"' ERR
status "Installing dependencies"
export DEBIAN_FRONTEND=noninteractive
apt-get install -y python3-venv libgl1 libegl1 libglfw3
python3 -m venv /opt/physai-tools
/opt/physai-tools/bin/pip install uv
uv=/opt/physai-tools/bin/uv
"$uv" python install 3.11
"$uv" venv --allow-existing --python 3.11 /opt/physai
source /opt/physai/bin/activate
"$uv" pip install 'torch==2.8.0' 'tensordict==0.9.1' 'playground[learning]==0.1.0' 'rsl-rl-lib==6.1.0' 'jax==0.6.2' 'jax-cuda12-plugin==0.6.2' 'jax-cuda12-pjrt==0.6.2' 'nvidia-cuda-nvcc-cu12==12.8.93' 'mujoco==3.5.0' 'mujoco-mjx==3.5.0' 'numpy==2.2.6' matplotlib
export XLA_PYTHON_CLIENT_PREALLOCATE=false MUJOCO_GL=egl PYTHONUNBUFFERED=1 PYTHONPATH="$PWD" MPLBACKEND=Agg
export PATH="$VIRTUAL_ENV/lib/python3.11/site-packages/nvidia/cuda_nvcc/bin:$PATH"
export LD_LIBRARY_PATH="$(find "$VIRTUAL_ENV/lib/python3.11/site-packages/nvidia" -name lib -type d | paste -sd:):/usr/lib/wsl/lib"
python -c 'import torch,jax; print(torch.cuda.get_device_name(),jax.devices("gpu")); assert torch.backends.cudnn.version() >= 90800; import jax.numpy as jnp; x=jax.device_put(jnp.ones((1,1,8,8)),jax.devices("gpu")[0]); print(jax.lax.conv_general_dilated(x,x,(1,1),"VALID").block_until_ready())'
echo 'Гипотеза до обучения: увеличение gripper_box с 4 до 8 повысит частоту захватов относительно baseline.' > "$out/hypothesis.md"
run() {
  local name=$1 envs=$2
  shift 2
  local dir="$out/$name"
  mkdir -p "$dir"
  status "Training $name"
  python train.py --device cuda:0 --num_envs "$envs" --max_iters 1001 --save_interval 1000 --seed 1 --exp_name "$PWD/$dir" "$@" > "$dir/train.log" 2>&1
  status "Evaluating $name"
  python scripts/gpu_evaluate.py --checkpoint "$dir/model_1000.pt" --device cuda:0 --episodes 10 --seed 42 > "$dir/eval.log" 2>&1
}
run baseline 512
run reduced_envs 128
run box_target_strong 512 --reward-scale box_target 80
run qpos_strong 512 --reward-scale robot_target_qpos 30
run gripper_strong 512 --reward-scale gripper_box 8
python scripts/gpu_report.py
status "Training and report complete"
