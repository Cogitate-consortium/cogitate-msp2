# Shared .run-marker helpers for AT-seen-no-go submitters (02/04/07/10).
# Last `status=` line wins. Skip successes and in-flight jobs; retry failures.

gppi_marker_last_status() {
    local f="$1"
    if [ ! -f "$f" ]; then
        echo ""
        return 1
    fi
    grep -E '^status=' "$f" 2>/dev/null | tail -n 1 | sed 's/^status=//'
}

# 0 = do not resubmit (OK or still running/queued). 1 = retry or no marker.
gppi_marker_is_complete_or_inflight() {
    local st
    st="$(gppi_marker_last_status "$1")" || return 1
    case "$st" in
        FEAT_OK | TIMECOURSE_OK | SUBMITTED | QUEUED) return 0 ;;
        *) return 1 ;;
    esac
}
