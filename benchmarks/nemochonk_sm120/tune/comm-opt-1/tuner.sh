set -eu
cd "$(dirname "$0")"
H=$HOME/nccl-tuner/src/plugins/tuner/example/nccl
for opt in probe tp8;do
 test "$opt" = probe && flag=-DPROBE || flag=
 gcc -std=c11 -fPIC -shared -O2 -Wall -Werror -Wl,-z,relro,-z,now -I"$H" $flag tp8.c -o "lib$opt.so"
done
