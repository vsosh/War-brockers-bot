#!/bin/sh
set -eu
umask 077

cd "$(dirname "$0")/pipeline"
if [ "$(uname -s)" != Linux ] || [ "$(uname -m)" != x86_64 ]; then
    printf '%s\n' 'This release supports Linux x86_64.' >&2
    exit 1
fi

if ! command -v uv >/dev/null 2>&1 || [ ! -x /usr/bin/chromium ]; then
    printf '%s\n' 'Install uv and system Chromium (/usr/bin/chromium).' >&2
    exit 1
fi

case "${1:-}" in
    --help|-h)
        printf '%s\n' 'Launch the SPEED 4v4 bot as a guest with ./run.sh.' \
            'Use ./run.sh --check to verify dependencies.' \
            'Use ./run.sh --sign-in-only --account-name NAME to sign in.' \
            'Use ./run.sh --account-name NAME --equip-sniper to play on your account.'
        exit 0
        ;;
    --check)
        exec uv run --locked python -B -m world3d.preflight
        ;;
    --sign-in-only)
        exec uv run --locked python -B speed_loop.py "$@"
        ;;
esac

for program in xvfb-run xauth; do
    if ! command -v "$program" >/dev/null 2>&1; then
        printf 'Install %s to run the bot on a virtual display.\n' "$program" >&2
        exit 1
    fi
done

export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
uv run --locked python -B -m world3d.prepare_maps
exec uv run --locked python -B speed_loop.py --background "$@"
