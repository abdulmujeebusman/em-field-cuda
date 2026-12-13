#!/usr/bin/env bash
# Schedule hard self-termination FIRST (before `set -e`), so any build/network error
# below can never leave the GPU instance running.
shutdown -h +${auto_terminate_minutes} "Auto-terminating T4 benchmark instance to prevent surprise billing"

set -euxo pipefail
export PATH="/usr/local/cuda/bin:$PATH"

cd /home/ubuntu
git clone "${repo_url}" em-field-cuda
chown -R ubuntu:ubuntu em-field-cuda
cd em-field-cuda

sudo -u ubuntu bash scripts/bench_t4.sh | tee /home/ubuntu/t4_bench.log
