#!/usr/bin/env bash
# Median decode speed of several engine builds, runs interleaved so drifts in clocks hit every build alike.
#   tools/bench_med.sh RUNS NTOK BIN@MODEL.tg [BIN@MODEL.tg ...]
R=$1; N=$2; shift 2; P="128000 791 6864 315 9822 374"
declare -A res
for r in $(seq 1 "$R"); do for c in "$@"; do
  v=$("${c%%@*}" "${c#*@}" gen "$N" $P | grep -o '[0-9.]* tok/s$' | cut -d' ' -f1); res[$c]+="$v "
done; done
for c in "$@"; do printf "%-70s median %s tok/s  (runs: %s)\n" "$c" "$(echo ${res[$c]} | tr ' ' '\n' | sort -n | awk '{a[NR]=$1} END {print (NR%2 ? a[(NR+1)/2] : (a[NR/2]+a[NR/2+1])/2)}')" "${res[$c]}"; done
