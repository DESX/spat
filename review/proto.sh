# Build the review programs and the repo's turbo tests with the prototype pass.
I="-Icore/include -Iturbo/include -Iturbo/src -Icore/tests -Iturbo/tests"; F="-std=c++17 -O3 -ffp-contract=fast -fno-math-errno -fno-trapping-math -pthread"
mkdir -p build-rev/p; cp build-rev/o/*.o build-rev/p/; g++ $F $I -c review/proto_siso_i16.cpp -o build-rev/p/turbo_src_siso_i16.cpp.o
for p in review/bler review/outliers review/shortened turbo/tests/test_turbo turbo/tests/stress_turbo; do g++ $F $I $p.cpp build-rev/p/*.o -o build-rev/p/$(basename $p) & done
g++ $F $I review/shortened.cpp build-rev/o/*.o -o build-rev/o/shortened & wait
