# Shared .run-marker helpers for EVC/no_slurm submitters (04/05/06).
# Last `status=` line wins. Skip successes and in-flight jobs; retry failures.

evc_marker_last_status() {
    local f="$1"
    if [ ! -f "$f" ]; then
        echo ""
        return 1
    fi
    grep -E '^status=' "$f" 2>/dev/null | tail -n 1 | sed 's/^status=//'
}

# 0 = do not resubmit (OK or still running/queued). 1 = retry or no marker.
evc_marker_is_complete_or_inflight() {
    local st
    st="$(evc_marker_last_status "$1")" || return 1
    case "$st" in
        FEAT_OK | OK | SUBMITTED | QUEUED) return 0 ;;
        *) return 1 ;;
    esac
}
