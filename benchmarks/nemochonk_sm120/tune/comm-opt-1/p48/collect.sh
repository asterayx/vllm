set -eu
for _ in $(seq 1 190); do
 if test -s nsys/full.nsys-rep; then sleep 3; nsys export --type=sqlite -o nsys/full.sqlite nsys/full.nsys-rep >nsys/export.log 2>&1;echo EXPORTED; exit;fi
 sleep 2
done
