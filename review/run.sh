#!/bin/sh
# Build and run the review programs (release and sanitized); from the repo root.
set -e
I="-Icore/include -Iturbo/include -Idespread/include -Iturbo/src -Idespread/src -Icore/tests"
F="-std=c++17 -ffp-contract=fast -fno-math-errno -fno-trapping-math -DDSP_HAVE_AVX2 -pthread"
X=$(uname -m); [ "$X" = x86_64 ] || F=$(echo "$F" | sed 's/-DDSP_HAVE_AVX2//')
one() { # dir flags
    mkdir -p $1; rm -f $1/*.o
    for s in core/src/*.cpp turbo/src/*.cpp despread/src/*.cpp; do
        a=; case $s in *avx2*) [ "$X" = x86_64 ] || continue; a="-mavx2 -mfma";; esac
        ${CXX:-g++} $F $2 $a $I -c $s -o $1/$(echo $s | tr / _).o &
    done; wait
    for p in bler outliers shortened despread_loop; do ${CXX:-g++} $F $2 $I review/$p.cpp $1/*.o -o $1/$p & done; wait
}
one build-rev/o "-O3"; [ -n "$NOSAN" ] || one build-rev/s "-O1 -g -fsanitize=address,undefined"
# Prototype of a clipped scale (review only, allocates): same programs, other pass.
mkdir -p build-rev/p; cp build-rev/o/*.o build-rev/p/
g++ $F -O3 $I -c review/proto_siso_i16.cpp -o build-rev/p/turbo_src_siso_i16.cpp.o
for p in bler outliers shortened; do g++ $F -O3 $I review/$p.cpp build-rev/p/*.o -o build-rev/p/$p & done; wait
