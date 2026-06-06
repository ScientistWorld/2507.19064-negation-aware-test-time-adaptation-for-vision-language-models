#!/bin/bash
# Download all data and models needed for this environment.
#
# Run on a node with internet access BEFORE building the container
# or submitting compute jobs.
#
# This script should be idempotent — safe to run multiple times.
# It should skip files that already exist.
#
# Update the storage estimate below as you add downloads.
#
# Estimated total download size: 1.0 GB
# Estimated disk usage after extraction: 1.2 GB
#
# This script writes only to workspace-local paths so it works on a fresh
# clone without relying on machine-local caches.

set -e

cd /home/user

mkdir -p data/downloads

if [ ! -e data/downloads/cifar-10-batches-py ]; then
    wget -nc https://www.cs.toronto.edu/~kriz/cifar-10-python.tar.gz -P data/downloads
    tar -xzf data/downloads/cifar-10-python.tar.gz -C data/downloads
fi

if [ ! -e data/downloads/cifar-100-python ]; then
    wget -nc https://www.cs.toronto.edu/~kriz/cifar-100-python.tar.gz -P data/downloads
    tar -xzf data/downloads/cifar-100-python.tar.gz -C data/downloads
fi

if [ ! -e data/downloads/clip-vit-base-patch32/config.json ]; then
    uvx --from huggingface_hub hf download openai/clip-vit-base-patch32 \
        --local-dir data/downloads/clip-vit-base-patch32
fi
