# Shared by the drivers in colab/ and runpod/. Source it; do not run it.

# with_deadline <seconds> <command...>: kills the command at its deadline.
# (perl's alarm stands in for `timeout`, which macOS does not ship.)
with_deadline() { perl -e 'alarm shift; exec @ARGV' "$@"; }

# colab_call <seconds> <colab arguments...>
# One CLI call that cannot outlive its deadline. The CLI has been seen to stay
# alive after reporting "Connection was lost", which would stall a driver for
# good.
colab_call() {
    local deadline=$1
    shift
    with_deadline "$deadline" colab "$@"
}

# retry <attempts> <command...>: repeats a failing command, a minute apart.
retry() {
    local attempts=$1 attempt
    shift
    for attempt in $(seq "$attempts"); do
        "$@" && return 0
        if [ "$attempt" -lt "$attempts" ]; then sleep 60; fi
    done
    return 1
}

# Polls that may fail in a row before a driver gives the VM up for lost.
MAX_FAILED_POLLS=4
