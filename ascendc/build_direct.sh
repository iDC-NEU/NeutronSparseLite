#!/usr/bin/env bash
set -eo pipefail
cd "$(dirname "$0")/.."
source build-ascend/env.sh
vendor=${ASCEND_CUSTOM_OPP_PATH%%:*} && g++ -std=c++17 -O3 -fPIC -shared ascendc/direct.cpp -I"$vendor/op_api/include" -I"$ASCEND_HOME_PATH/include" -L"$vendor/op_api/lib" -L"$ASCEND_HOME_PATH/lib64" -lcust_opapi -lopapi -lnnopbase -lascendcl -o build-ascend/libneu_direct.so
