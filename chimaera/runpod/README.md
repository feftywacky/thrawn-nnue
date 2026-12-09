# Training on Runpod

`runpod/train.sh` is `colab/train.sh` with a Runpod GPU pod in place of the
Colab VM. The packing, the hold-out, the variants, the checkpoints that are
downloaded as they are written and the scripts that run on the machine are the
same; `colab/README.md` describes them. Only how the machine is rented, reached
and released differs (`runpod/backend.sh`).

```bash
runpod/train.sh --gpu "NVIDIA RTX A6000,NVIDIA GeForce RTX 4090" \
    --data data/gen0 --holdout-list data/holdout.txt --name thrawn-nn-3 --out nets \
    --scale 268 --epochs 3 -- --batch-size 2048 --wdl 0.1
```

`--gpu` takes one GPU type id or several separated by commas, tried in that
order: the stock of a type on Secure Cloud comes and goes within minutes, and
the cheaper cards are often out. The pod costs what the type that was granted
costs, so list only types whose price is acceptable.

## Once

```bash
brew install runpod/runpodctl/runpodctl
runpodctl doctor          # asks for an API key (console.runpod.io/user/settings) and registers an ssh key
runpodctl user            # prints the account and its balance when the key works
runpodctl ssh list-keys   # the key must be registered before a pod is created
```

Runpod's own guide for coding agents is at https://agents.runpod.io/: it
installs a plugin with their skills and a hosted connector. The connector
cannot open an ssh session or move files, so this script uses the CLI.

## What a run costs

A pod is billed by the second from the moment it is created until it is
removed, at the GPU's hourly price (`runpodctl gpu list` prints the prices and
which data centers have stock). `--gpu` has no default for that reason. A run
pays for, in order: pulling the image and booting (a minute or two), the
uploads, building the trainer (about five minutes: Rust toolchain, bullet with
CUDA), and the training itself.

Nothing is kept on Runpod. The pod has a container disk only
(`RUNPOD_DISK_GB`, default 60), no network volume, and everything worth
keeping is downloaded while the run goes.

## The pod is always removed

- `train.sh` removes the pod when it exits, however it exits.
- If creating the pod fails halfway (scheduled, but ssh never answered), the
  pod exists and is billed: it is looked up by the run's name and removed.
- The pod removes itself `RUNPOD_MAX_HOURS` hours after it started (default 6)
  if nothing else has, so a laptop that falls asleep cannot leave it running.
  Raise the variable for a longer run. A pod has `runpodctl` and an API key
  of its own for this; the script says so if one of them is missing.
- A removal that fails is printed in capitals with the command to run by hand.

After a run, `runpodctl pod list --all` should show nothing left of it.

## Settings

| variable | default | |
|---|---|---|
| `RUNPOD_TEMPLATE` | `runpod-torch-v280` | Runpod's PyTorch template: a CUDA 12.8 development image with sshd. bullet links against the CUDA toolkit, which a runtime-only image lacks. |
| `RUNPOD_DISK_GB` | 60 | container disk; a dataset of 300 million positions takes about 7 GB unpacked |
| `RUNPOD_MAX_HOURS` | 6 | the pod's own deadline (`RUNPOD_DEADLINE_SECONDS` gives it in seconds) |

`--gpu-wait MINUTES` retries the creation every five minutes when the GPU type
is out of stock. Secure Cloud is the CLI's default and is what this uses.
