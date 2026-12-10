# The Runpod side of colab/train.sh (--backend runpod): a GPU pod, reached over
# ssh. Sourced by train.sh; colab/backend.sh describes the five functions.
#
# Needs `runpodctl` (v3.1.1 or later) with an API key it can read, and an ssh
# key registered with the account BEFORE the pod is created: `runpodctl doctor`
# sets up both. See README.md in this directory.
#
# A pod is billed by the second from creation until it is removed. Three things
# see to the removal: train.sh's exit trap calls vm_stop, vm_stop looks the pod
# up by this run's name when it has no id (a creation that failed halfway), and
# the pod removes itself after RUNPOD_MAX_HOURS whatever happens to this
# machine.
REMOTE=${THRAWN_REMOTE_ROOT:-/content}
DEFAULT_GPU=""
RUNPOD_TEMPLATE=${RUNPOD_TEMPLATE:-runpod-torch-v280}
RUNPOD_DISK_GB=${RUNPOD_DISK_GB:-60}
RUNPOD_MAX_HOURS=${RUNPOD_MAX_HOURS:-6}
RUNPOD_DEADLINE_SECONDS=${RUNPOD_DEADLINE_SECONDS:-$(( RUNPOD_MAX_HOURS * 3600 ))}
POD_NAME="$SESSION-$(date +%m%d-%H%M%S)"
POD="" POD_HOST="" POD_PORT="" POD_KEY=""

# Pod addresses are recycled, so a host key says nothing from one pod to the
# next; Runpod's own guidance for scripts is to skip the check.
SSH_OPTIONS=(-o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o LogLevel=ERROR
             -o BatchMode=yes -o ConnectTimeout=20 -o ServerAliveInterval=15 -o ServerAliveCountMax=4)

# json_field <key>[.<key>...]: the value at that path of the JSON on stdin, or nothing.
json_field() {
    python3 -c '
import json, sys
try:
    value = json.load(sys.stdin)
    for key in sys.argv[1].split("."):
        value = value[key]
    print(value)
except Exception:
    pass' "$1"
}

# pod_ssh <seconds> <command>: runs it on the pod; stdin goes to the command.
pod_ssh() {
    local deadline=$1 identity=()
    shift
    [ -z "$POD_KEY" ] || identity=(-i "$POD_KEY")
    perl -e 'alarm shift; exec @ARGV' "$deadline" ssh "${SSH_OPTIONS[@]}" ${identity[@]+"${identity[@]}"} \
        -p "$POD_PORT" "root@$POD_HOST" "$@"
}

pod_scp() {  # pod_scp <seconds> <from> <to>
    local deadline=$1 identity=()
    shift
    [ -z "$POD_KEY" ] || identity=(-i "$POD_KEY")
    perl -e 'alarm shift; exec @ARGV' "$deadline" scp -q "${SSH_OPTIONS[@]}" ${identity[@]+"${identity[@]}"} \
        -P "$POD_PORT" "$@"
}

vm_start() {
    command -v runpodctl > /dev/null || { echo "runpodctl is not installed (runpod/README.md)" >&2; return 1; }
    runpodctl user > /dev/null 2>&1 || { echo "runpodctl has no working API key: run 'runpodctl doctor'" >&2; return 1; }

    # --gpu takes one GPU type or several, separated by commas and tried in
    # that order: stock of a type comes and goes within minutes.
    local wait_until=$(( $(date +%s) + GPU_WAIT * 60 )) created info choices choice rate attempt root
    IFS=',' read -r -a choices <<< "$GPU"
    while [ -z "$POD" ]; do
        for choice in "${choices[@]}"; do
            echo "creating pod $POD_NAME: $choice, template $RUNPOD_TEMPLATE, $RUNPOD_DISK_GB GB disk"
            if created=$(runpodctl pod create --name "$POD_NAME" --template-id "$RUNPOD_TEMPLATE" \
                    --gpu-id "$choice" --cloud-type SECURE --min-cuda-version 12.8 \
                    --container-disk-in-gb "$RUNPOD_DISK_GB" --ports "22/tcp" \
                    --wait --wait-timeout 15m 2> "$STAGE/pod-create.err"); then
                POD=$(printf '%s' "$created" | json_field id)
                if [ -n "$POD" ]; then
                    rate=$(printf '%s' "$created" | json_field cost)
                    [ -n "$rate" ] || rate=$(printf '%s' "$created" | json_field costPerHr)
                    echo "pod $POD: $choice${rate:+, $rate USD an hour as the API reports it}"
                    break
                fi
                echo "pod create printed no id:" >&2
                printf '%s\n' "$created" >&2
            else
                cat "$STAGE/pod-create.err" >&2
                # A creation that timed out leaves a pod that is billed all
                # the same; the error names it.
                POD=$(json_field id < "$STAGE/pod-create.err")
            fi
            # By its id if the error gave one, else by this run's name.
            vm_stop
        done
        [ -z "$POD" ] || break
        if [ "$(date +%s)" -ge "$wait_until" ]; then
            echo "no pod of: $GPU" >&2
            return 1
        fi
        echo "none of these at $(date +%H:%M); trying again in five minutes"
        sleep 300
    done

    pod_attach "$created"
}

# pod_attach [what `pod create --wait` printed]: finds the ssh address of
# $POD, waits for the key to be accepted and starts the pod's own deadline.
# Also the way in for a pod that was not created here: the CLI cannot choose
# a CPU pod's type or size, so those are created elsewhere (the connector's
# create-pod, or the console) and handed over by id (tune.sh --pod).
pod_attach() {
    local created=${1:-} info attempt root
    # The address is the "ssh" object of what `pod create --wait` prints, and
    # of `pod get` after that. (`ssh info` has kept answering "pod not ready:
    # no container reported yet" for half an hour about pods whose sshd was
    # up eleven seconds after creation, so it is not asked.)
    ssh_object() { python3 -c 'import json, sys
try: print(json.dumps(json.load(sys.stdin).get("ssh") or {}))
except Exception: print("{}")'; }
    info=$(printf '%s' "$created" | ssh_object)
    for attempt in $(seq 30); do
        [ -z "$(printf '%s' "$info" | json_field ip)" ] || break
        sleep 10
        info=$(runpodctl pod get "$POD" 2> /dev/null | ssh_object)
    done
    POD_HOST=$(printf '%s' "$info" | json_field ip)
    POD_PORT=$(printf '%s' "$info" | json_field port)
    # The private key the CLI would use: among the values of ssh_key, or after
    # -i in ssh_command, or where `runpodctl doctor` puts it.
    POD_KEY=$(printf '%s' "$info" | python3 -c '
import json, os, re, sys
try:
    info = json.load(sys.stdin)
except Exception:
    info = {}
key = info.get("ssh_key")
candidates = [str(value) for value in key.values()] if isinstance(key, dict) else [str(key or "")]
found = re.search(r"-i\s+(\"[^\"]+\"|\S+)", str(info.get("ssh_command", "")))
if found:
    candidates.append(found.group(1).strip("\""))
candidates.append("~/.runpod/ssh/runpodctl-ssh-key")
for path in candidates:
    path = os.path.expanduser(path)
    if os.path.isfile(path) and not path.endswith(".pub"):
        print(path)
        break')
    if [ -z "$POD_HOST" ] || [ -z "$POD_PORT" ]; then
        echo "no ssh address for pod $POD:" >&2
        printf '%s\n' "$info" >&2
        return 1
    fi
    [ -z "$(printf '%s' "$info" | json_field setup)" ] || echo "runpodctl says the local ssh key needs fixing: run 'runpodctl doctor'" >&2
    echo "pod $POD at $POD_HOST:$POD_PORT"

    # sshd can answer before the account's key is in place: allow it a minute.
    root=$(printf '%q' "$REMOTE")
    for attempt in 1 2 3 4 5 6; do
        if pod_ssh 60 "mkdir -p $root" < /dev/null; then break; fi
        if [ "$attempt" -eq 6 ]; then
            echo "pod $POD does not accept the ssh key: is one registered (runpodctl ssh list-keys)?" >&2
            return 1
        fi
        sleep 10
    done

    # The pod's own deadline: if this machine sleeps or loses its connection,
    # nobody else would remove the pod. The CLI and an API key scoped to the pod
    # are in the container; the key is in the main process's environment, not
    # in an ssh session's.
    if pod_ssh 60 "cat > $root/deadline.sh; setsid bash $root/deadline.sh > /dev/null 2>&1 < /dev/null &" <<EOF
source /etc/rp_environment 2> /dev/null
[ -n "\${RUNPOD_API_KEY:-}" ] || export RUNPOD_API_KEY=\$(tr '\\0' '\\n' < /proc/1/environ | sed -n 's/^RUNPOD_API_KEY=//p')
command -v runpodctl > /dev/null && [ -n "\${RUNPOD_API_KEY:-}" ] || echo "no runpodctl or no key in the pod" > $root/deadline.failed
sleep $RUNPOD_DEADLINE_SECONDS
runpodctl pod remove $POD || runpodctl remove pod $POD || runpodctl pod stop $POD || runpodctl stop pod $POD
EOF
    then
        sleep 2
        if pod_ssh 60 "test -e $root/deadline.failed" < /dev/null; then
            echo "the pod cannot remove itself (no runpodctl or no key in it): it relies on this script" >&2
        else
            echo "the pod removes itself after $RUNPOD_DEADLINE_SECONDS seconds if this script has not"
        fi
    else
        echo "could not set the pod's own deadline: it relies on this script to be removed" >&2
    fi
}

vm_stop() {
    local ids id attempt removed
    command -v runpodctl > /dev/null || return 0
    if [ -n "$POD" ]; then
        ids=$POD
    else
        ids=$(runpodctl pod list --all 2> /dev/null | python3 -c '
import json, sys
try:
    pods = json.load(sys.stdin)
except Exception:
    pods = []
if isinstance(pods, dict):
    pods = next((value for value in pods.values() if isinstance(value, list)), [])
print(" ".join(pod["id"] for pod in pods if isinstance(pod, dict) and pod.get("name") == sys.argv[1]))' "$POD_NAME")
    fi
    for id in $ids; do
        removed=0
        for attempt in 1 2 3; do
            if runpodctl pod remove "$id" > /dev/null 2>&1; then removed=1; break; fi
            sleep 5
        done
        if [ "$removed" -eq 1 ]; then
            echo "removed pod $id"
        else
            echo "COULD NOT REMOVE POD $id. It is still billed: runpodctl pod remove $id" >&2
        fi
    done
    POD=""
}

vm_upload() {  # <seconds> <local> <remote>
    pod_scp "$1" "$2" "root@$POD_HOST:$3"
}

vm_download() {  # <seconds> <remote> <local>
    pod_scp "$1" "root@$POD_HOST:$2" "$3"
}

# The job script travels on stdin each time, like `colab exec -f`: the pod
# always runs the version in this working tree.
vm_job() {  # <action> <seconds allowed> [--env NAME=VALUE]...
    local action=$1 quiet=$2 pairs
    shift 2
    pairs=("THRAWN_ROOT=$REMOTE" "THRAWN_ACTION=$action")
    while [ $# -gt 0 ]; do
        case "$1" in
            --env) pairs+=("$2"); shift 2 ;;
            *) echo "vm_job: unexpected argument '$1'" >&2; return 2 ;;
        esac
    done
    pod_ssh $(( quiet + 60 )) "env $(printf '%q ' "${pairs[@]}") python3 -u -" < "$HERE/train_job.py"
}
