set -eu
/usr/local/cuda-13.2/bin/nvcc -std=c++17 -arch=sm_120 -O3 --shared -Xcompiler=-fPIC tiny.cu -o libtiny.so
