# Training and tuning on Runpod

`runpod/train.sh` is `colab/train.sh` with a Runpod GPU pod in place of the
Colab VM; [`colab/README.md`](../colab/README.md) describes its options. Only
how the machine is rented, reached and released differs (`runpod/backend.sh`).

```bash
runpod/train.sh --gpu "NVIDIA RTX A6000,NVIDIA GeForce RTX 4090" \
    --data data/gen1 --name chimaera-gen1 --out nets --epochs 3 -- --batch-size 2048 --wdl 0.1
```

`--gpu` takes one GPU type id or several separated by commas, tried in that
order; `--gpu-wait MINUTES` keeps trying every five minutes when all are out of
stock. The pod costs what the granted type costs, so list only types whose price
is acceptable.

## Once

```bash
brew install runpod/runpodctl/runpodctl   # Linux: the release binary, github.com/runpod/runpodctl
runpodctl doctor          # asks for an API key (console.runpod.io/user/settings) and registers an ssh key
runpodctl user            # prints the account and its balance when the key works
runpodctl ssh list-keys   # the key must be registered before a pod is created
```

## Cost, and how the pod is removed

A pod is billed by the second from its creation until it is removed, at the
GPU's hourly price (`runpodctl gpu list` prints prices and stock). Booting takes
a minute or two and building the trainer about five. Nothing is kept on Runpod:
the pod has a container disk only, and results are downloaded while the run
goes.

- The script removes the pod when it exits, however it exits, including one
  whose creation failed halfway.
- The pod removes itself after `RUNPOD_MAX_HOURS` if nothing else has, so a
  laptop that falls asleep cannot leave it running. Raise it for a longer run.
- A removal that fails is printed in capitals with the command to run by hand.

After a run, `runpodctl pod list --all` should show nothing left of it.

| variable | default | |
|---|---|---|
| `RUNPOD_TEMPLATE` | `runpod-torch-v280` | a CUDA 12.8 development image with sshd; bullet links against the CUDA toolkit, which a runtime-only image lacks |
| `RUNPOD_DISK_GB` | 60 | container disk; a dataset of 300 million positions takes about 7 GB unpacked |
| `RUNPOD_MAX_HOURS` | 6 | the pod's own deadline |

## Training from binpacks

`runpod/train_binpack.sh` trains on public binpack data that the pod downloads
itself, so nothing large passes through this machine:

```bash
runpod/train_binpack.sh --gpu "NVIDIA RTX PRO 4500 Blackwell" --name chimaera-new --out nets/new \
    --url <URL of a .binpack file>[,<URL>...] \
    --superbatches 600 -- --scale 400 --wdl 0.0 --threads 12 --buffer-mb 16384 --save-rate 100
```

600 superbatches are 10 billion positions. `--hours` (default 3) is the pod's
deadline here. The speed is about 1.0 million positions a second on an RTX
A5000, limited by the GPU: 17 minutes for a billion, which costs $0.08 there.

`--subset GB` downloads only that much of each file, in ranges spread evenly over
it; a gigabyte is about 200 million positions. `--resume-weights
FILE.weights.bin` fine-tunes from the float weights of an earlier run.

A network trained at `--scale 400` needs a lower
[output scale](../docs/chimaera_spec.md#output-scale) to fit the engine's
search margins.

## Tuning search constants

`runpod/tune.sh` runs the engine's `tools/spsa.py` (`make TUNE=1`) on a CPU pod,
then plays the tuned values against the defaults:

```bash
runpod/tune.sh --pod <ID> --engine ../thrawn --rev main --net nets/chimaera-50b-s214.nnue \
    --book book.epd --out data/tune
```

The CLI cannot choose a CPU pod's type or size, so create the pod first (in the
console or through Runpod's connector, with template `runpod-torch-v280` and an
ssh port) and pass its id; from then on the script owns it and removes it. The
header of `tune_job.sh`, the pod's side, describes a dry run off a pod.

On 32 vCPUs 20,000 games at 5+0.05 take about 2.8 hours. The last run moved no
constant by a full step and gained +0.7 +/- 6.6 Elo
(`results/spsa-10b-s214-check.txt`).
