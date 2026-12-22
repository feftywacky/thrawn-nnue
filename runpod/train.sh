#!/bin/bash
# Trains Chimaera networks on a Runpod GPU pod: colab/train.sh with the Runpod
# backend, so every option of that script applies (run it without arguments
# for the list). README.md in this directory has the one-time setup.
#
#   runpod/train.sh --gpu "NVIDIA GeForce RTX 4090" --data data/gen1 --name chimaera-new --out nets
exec "$(cd "$(dirname "$0")" && pwd)/../colab/train.sh" --backend runpod "$@"
