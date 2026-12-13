#!/bin/bash

set -e

cmake --build build

echo "===== COLD CACHE ====="

sync
sudo sh -c 'echo 1 > /proc/sys/vm/drop_caches'

./build/engine

echo "===== WARM CACHE ====="

./build/engine