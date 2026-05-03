#!/bin/bash
#SBATCH --gpus=1
#SBATCH -p gpu_a800
module purge
module load cuda/12.8 gcc/12.4.0 cudnn/9.6.0.74_cuda12 miniforge3/25.11.0-1 nccl/2.26_cuda12.8
source activate 2.7.0+cuda128_cp310
export MAX_JOBS=12
export CC=gcc
export CXX=g++
export TORCH_CUDA_ARCH_LIST="8.0"
export NCCL_P2P_DISABLE=1
export PYTHONUNBUFFERED=1
export https_proxy=http://u-MS9MdQ:Qixfk8ku@10.248.0.7:3128
export http_proxy=http://u-MS9MdQ:Qixfk8ku@10.248.0.7:3128
python main_multi_player_npg_learn.py