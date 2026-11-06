#!/usr/bin/env bash
# run_bitexact.sh - verifica il CONTRATTO di bit-esattezza di LLMCPU.
# Compila gli stessi kernel in piu' varianti (scalare PURO / SIMD nativo / -O0 / SIMD + OpenMP)
# e confronta bit per bit le uscite (`--dump`) su ingressi sintetici deterministici.
# Uso: LLMCPU/tests/run_bitexact.sh   (nessun argomento; scrive solo in una cartella temporanea)
# Nota: se l'ambiente definisce LDFLAGS puo' interferire col link: usare `env -u LDFLAGS`.
set -euo pipefail
HERE="$(cd "$(dirname "$0")/.." && pwd)"
T="$(mktemp -d "${TMPDIR:-/tmp}/llmcpu_bx.XXXXXX")"; trap 'rm -rf "$T"' EXIT
CC="${CC:-cc}"
SRC=("$HERE/src/llmcpu_kernels.c" "$HERE/tests/test_llmcpu.c")
BASE=(-std=c99 -Wall -Wextra -Wshadow -ffp-contract=off -I"$HERE/include")
ARCH=(-mcpu=native)
case "$(uname -m)" in x86_64|amd64) ARCH=(-march=native);; esac

build() {
  local name="$1"; shift
  "$CC" "$@" "${SRC[@]}" "${BASE[@]}" -lm -o "$T/$name"
  "$T/$name" --dump "$T/$name.dump" >"$T/$name.log" || { cat "$T/$name.log"; echo "FAIL: $name"; exit 1; }
  echo "  built+ran: $name"
}

# scalare PURO: macro SIMD rimosse (niente intrinseci) e auto-vettorizzazione disattivata
NOVEC=(-fno-vectorize -fno-slp-vectorize)
"$CC" "${NOVEC[@]}" -x c -c /dev/null -o "$T/nv.o" 2>/dev/null || NOVEC=(-fno-tree-vectorize -fno-tree-slp-vectorize)
build scalar  -O2 "${ARCH[@]}" -U__ARM_NEON -U__AVX2__ -U__AVX__ "${NOVEC[@]}"
build native  -O3 "${ARCH[@]}"
build native0 -O0 "${ARCH[@]}"

OMP=0
if "$CC" -O3 "${ARCH[@]}" -fopenmp "${SRC[@]}" "${BASE[@]}" -lm -o "$T/omp" 2>/dev/null; then
  "$T/omp" --dump "$T/omp.dump" >"$T/omp.log"; echo "  built+ran: omp"; OMP=1
elif [ -d /opt/homebrew/opt/libomp ] && "$CC" -O3 "${ARCH[@]}" -Xpreprocessor -fopenmp \
       -I/opt/homebrew/opt/libomp/include "${SRC[@]}" "${BASE[@]}" -lm \
       -L/opt/homebrew/opt/libomp/lib -lomp -o "$T/omp" 2>/dev/null; then
  "$T/omp" --dump "$T/omp.dump" >"$T/omp.log"; echo "  built+ran: omp (libomp Homebrew)"; OMP=1
fi
[ "$OMP" = 1 ] || echo "  (OpenMP non disponibile: variante omp saltata)"

rc=0
for v in native native0 omp; do
  [ -f "$T/$v.dump" ] || continue
  if cmp -s "$T/scalar.dump" "$T/$v.dump"; then echo "  BIT-IDENTICO: scalar == $v"
  else echo "  DIVERGE: scalar != $v"; rc=1; fi
done
[ "$rc" = 0 ] && echo "OK: contratto di bit-esattezza rispettato"
exit $rc
