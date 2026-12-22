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
brew install runpod/runpodctl/runpodctl   # Linux: the release binary, github.com/runpod/runpodctl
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

## Training from binpacks

`runpod/train_binpack.sh` trains on binpacks the pod downloads itself (public
training sets), so nothing large passes
through this machine:

```bash
runpod/train_binpack.sh --gpu "NVIDIA RTX PRO 4500 Blackwell" --name chimaera-10b --out nets/10b \
    --url https://HOST/nodes5000pv2_UHO.binpack \
    --superbatches 600 -- --scale 400 --wdl 0.0 --threads 12 --buffer-mb 16384 --save-rate 100
```

Measured on an RTX PRO 4500 (32 GB): 5.2 million positions a second with the
GPU 97% busy, so 10 billion positions take 32 minutes; the 40 GB file
downloads in six minutes. `--resume-net FILE.nnue` fine-tunes an exported
network: `inspect unquantise` rebuilds its float weights, and the pod checks
that they export back to the same bytes before it trains.

A network trained at `--scale 400` on this data scores about 1.85 times what
thrawn-nn-2 does on the same positions. The search's margins are in
centipawns, so the scale in the network's header (bytes 36 to 39) has to come
down to match: 214 played level with thrawn-nn-2, 400 lost 139 Elo.

## Tuning search constants

`runpod/tune.sh` runs the engine's `tools/spsa.py` (branch `selfplay-nnue`,
`make TUNE=1`) on a CPU pod, with matches before and after, and
`runpod/tune_job.sh` is the pod's side of it. The CLI cannot choose a CPU
pod's type or size, so the pod is created first (the connector's create-pod
with `cpu: {id, vcpuCount}`, template `runpod-torch-v280` for its sshd and
compiler) and handed over with `--pod`; from then on the script owns it and
removes it. `tune_job.sh` also runs off a pod for a dry run: its header says
how.

Measured on a `cpu3c` pod with 32 vCPUs (0.96 USD an hour) and 28 workers: no
game of the probe round lost on the clock; 20,000 SPSA games at 5+0.05 took
166 minutes and a 2,000-game match at 8+0.08 took 29, so the run of
2026-12-10 cost 3.20 USD. Its result is the reason not to repeat it lightly:
no constant moved by as much as one final step, and the tuned values scored
+0.7 +/- 6.6 Elo against the defaults over 2,000 games
(`data/chimaera/tune/10b-s214/`). The constants were left as they are.
