#!/bin/bash
# Download all data and models needed for this environment.
#
# Run on a node with internet access BEFORE building the container or
# submitting jobs. Idempotent: every fetch is skipped when its target exists.
#
# Estimated total download size: 2.3 GB
#   CLIP ViT-B/32 (HF, PyTorch weights + tokenizer)   ~0.6 GB
#   COCO val2017 images                                ~0.8 GB
#   CIFAR-10 + CIFAR-100 (python versions)             ~0.3 GB
# Estimated disk usage after extraction: 2.3 GB
#
# Layout:
#   data/downloads/clip-vit-base-patch32/   pretrained model (weights sha256-checked by the evaluators)
#   data/downloads/coco-val2017/            5,000 COCO val2017 images (adaptation + evaluation images)
#   data/downloads/cifar-10-batches-py/     CIFAR-10 training batches (visible train-slice scoring)
#   data/downloads/cifar-100-python/        CIFAR-100 training set + meta (visible train-slice scoring)
#   eval/test/downloads/cifar-*/            CIFAR test sets (hidden test only)
# The NegBench caption files are already committed in derived form
# (data/negbench_tta/, eval/train/assets/, eval/test/assets/).

set -e

cd /home/user

mkdir -p data/downloads eval/test/downloads

# --- CLIP ViT-B/32 -----------------------------------------------------------
CLIP_DIR=data/downloads/clip-vit-base-patch32
mkdir -p "$CLIP_DIR"
for f in config.json preprocessor_config.json tokenizer_config.json special_tokens_map.json \
         vocab.json merges.txt tokenizer.json pytorch_model.bin; do
    if [ ! -s "$CLIP_DIR/$f" ]; then
        wget -q -O "$CLIP_DIR/$f" "https://huggingface.co/openai/clip-vit-base-patch32/resolve/main/$f"
    fi
done

# --- COCO val2017 ------------------------------------------------------------
if [ ! -e data/downloads/coco-val2017/000000000139.jpg ]; then
    wget -nc http://images.cocodataset.org/zips/val2017.zip -P data/downloads
    unzip -q -o data/downloads/val2017.zip -d data/downloads
    rm -rf data/downloads/coco-val2017
    mv data/downloads/val2017 data/downloads/coco-val2017
    rm -f data/downloads/val2017.zip
fi

# --- CIFAR-10: training batches are visible, the test batch is hidden-test only
if [ ! -e data/downloads/cifar-10-batches-py/data_batch_1 ] || [ ! -e eval/test/downloads/cifar-10-batches-py/test_batch ]; then
    tmp=$(mktemp -d)
    wget -q https://www.cs.toronto.edu/~kriz/cifar-10-python.tar.gz -O "$tmp/cifar-10-python.tar.gz"
    tar -xzf "$tmp/cifar-10-python.tar.gz" -C "$tmp"
    mkdir -p data/downloads/cifar-10-batches-py eval/test/downloads/cifar-10-batches-py
    cp "$tmp"/cifar-10-batches-py/data_batch_* "$tmp"/cifar-10-batches-py/batches.meta data/downloads/cifar-10-batches-py/
    cp "$tmp"/cifar-10-batches-py/test_batch "$tmp"/cifar-10-batches-py/batches.meta eval/test/downloads/cifar-10-batches-py/
    rm -rf "$tmp"
fi

# --- CIFAR-100: training set is visible, the test set is hidden-test only ----
if [ ! -e data/downloads/cifar-100-python/train ] || [ ! -e eval/test/downloads/cifar-100-python/test ]; then
    tmp=$(mktemp -d)
    wget -q https://www.cs.toronto.edu/~kriz/cifar-100-python.tar.gz -O "$tmp/cifar-100-python.tar.gz"
    tar -xzf "$tmp/cifar-100-python.tar.gz" -C "$tmp"
    mkdir -p data/downloads/cifar-100-python eval/test/downloads/cifar-100-python
    cp "$tmp"/cifar-100-python/train "$tmp"/cifar-100-python/meta data/downloads/cifar-100-python/
    cp "$tmp"/cifar-100-python/test "$tmp"/cifar-100-python/meta eval/test/downloads/cifar-100-python/
    rm -rf "$tmp"
fi

echo "download complete"
