#!/bin/bash

set -e

cmake --build build

echo "===== COLD CACHE ====="

sync
sudo sh -c 'echo 1 > /proc/sys/vm/drop_caches'

sudo perf stat \
    -e task-clock,context-switches,cpu-migrations,page-faults,cycles,instructions,cache-references,cache-misses \
    -- ./build/engine

echo "===== WARM CACHE ====="

sudo perf stat \
    -e task-clock,context-switches,cpu-migrations,page-faults,cycles,instructions,cache-references,cache-misses \
    -- ./build/engine