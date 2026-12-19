set -eu
/usr/local/cuda-13.2/bin/nvcc -std=c++17 -arch=sm_120 -O3 --shared -Xcompiler=-fPIC tiny2.cu -o libtiny2.so
