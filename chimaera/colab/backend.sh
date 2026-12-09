# The Colab side of train.sh: how a GPU VM is rented, reached and released.
# Sourced by train.sh. runpod/backend.sh has the same five functions for a
# Runpod pod; train.sh --backend picks one.
#
#   vm_start                                   rent the machine, or return non-zero
#   vm_stop                                    release it; safe to call at any time
#   vm_upload <seconds> <local> <remote>       copy a file there within a deadline
#   vm_download <seconds> <remote> <local>     copy a file back
#   vm_job <action> <quiet> [--env N=V]...     run train_job.py's action there
#
# REMOTE is the directory on the machine that train_job.py works in.
REMOTE=/content
DEFAULT_GPU=T4
VM_STARTED=0

vm_start() {
    local wait_until=$(( $(date +%s) + GPU_WAIT * 60 ))
    until colab_call 600 new -s "$SESSION" --gpu "$GPU"; do
        # A request that timed out here may still have been granted there.
        if colab_call 120 sessions 2> /dev/null | grep -q -F "[$SESSION]"; then
            colab_call 120 stop -s "$SESSION" || true
        fi
        if [ "$(date +%s)" -ge "$wait_until" ]; then
            echo "no $GPU session" >&2
            return 1
        fi
        echo "no $GPU at $(date +%H:%M); asking again in five minutes"
        sleep 300
    done
    VM_STARTED=1
}

vm_stop() {
    [ "$VM_STARTED" -eq 1 ] || return 0
    colab_call 120 stop -s "$SESSION" || true
    VM_STARTED=0
}

vm_upload() {
    local deadline=$1
    shift
    colab_call "$deadline" upload -s "$SESSION" "$@"
}

vm_download() {
    local deadline=$1
    shift
    colab_call "$deadline" download -s "$SESSION" "$@"
}

vm_job() {  # <action> <seconds without output allowed> [--env NAME=VALUE]...
    local action=$1 quiet=$2
    shift 2
    colab_call $(( quiet + 60 )) exec -s "$SESSION" --timeout "$quiet" --env "THRAWN_ACTION=$action" "$@" \
        -f "$HERE/train_job.py"
}
