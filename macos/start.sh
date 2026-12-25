#!/bin/bash
# Runs in the user's Application Support folder. The signed bundle stays read-only.
# Modes:
#   start.sh --download-weights        Install runtime + download untuned base weights, then exit
#   start.sh --record PARTICIPANT      Install runtime + starting checkpoint, then launch browser recorder/tuner
#   start.sh --check                   Verify runtime, panel, and reader loading
#   start.sh [live args...]            Run silent_dive.live (never downloads weights unasked unless SILENT_DIVE_AUTO_DOWNLOAD_WEIGHTS=1)
set -euo pipefail
umask 077
resources=$(dirname "$0")
bin="$resources/../MacOS"
export SILENT_DIVE_HOME="$PWD" SILENT_DIVE_PANEL="$bin/panel"
mkdir -p vendor weights runs

ensure_runtime() {
    echo "Installing the Python runtime..."
    export UV_PROJECT_ENVIRONMENT="$PWD/.venv"
    "$bin/uv" sync --project "$resources" --no-config --frozen --no-dev --no-install-project --managed-python --python 3.12

    download() {
        /usr/bin/curl --fail --silent --show-error --location --retry 3 --connect-timeout 30 "$1" -o "$2.part"
        echo "$3  $2.part" | /usr/bin/shasum -a 256 -c -
        mv "$2.part" "$2"
    }
    repo() {
        local name=${1#*/}
        [[ -f vendor/$name/.$2 ]] && return
        echo "Installing $name..."
        download "https://codeload.github.com/$1/tar.gz/$2" "$name.tar.gz" "$3"
        mkdir -p "vendor/$name"
        tar -xzf "$name.tar.gz" --strip-components 1 -C "vendor/$name"
        touch "vendor/$name/.$2"
        rm "$name.tar.gz"
    }
    repo mpc001/auto_avsr 182b62837773ab01052d4ac21ef1d2203ea7d267 454708487944b03020eb9cf73cc8aa49eab8806a3c2de699bc8b01dc94155473
    repo amanvirparhar/chaplin 7aee1f8fca776ce4f63690063310b53573b7d804 0f616d9727dd31b885b2ecce0f35f196521f1ae2cf4ee29abf7c259e70ec85e2
    repo walidboulanouar/freefall 67d375713405aab12cea4bc5eadab121d822af71 610b2b115532f8505d6ded6236ee02cfb08aa01fb0e1cf83bee3fc30f3a61d9e
    repo ahaliassos/usr2 e9e9c94e8d827efbb28e9a4b9d5d2d97a583b129 e54c363b81b5d01aec252029568b4fe4d62bc82ae15faaeca998a9773cfac22a
}

download_weights() {
    download() {
        /usr/bin/curl --fail --silent --show-error --location --retry 3 --connect-timeout 30 "$1" -o "$2.part"
        echo "$3  $2.part" | /usr/bin/shasum -a 256 -c -
        mv "$2.part" "$2"
    }
    while read -r digest file; do
        [[ -f $file ]] && continue
        echo "Downloading $file..."
        case $file in
            weights/chaplin.*) model=LRS3_V_WER19.1 ;;
            weights/lm.*) model=lm_en_subword ;;
        esac
        download "https://huggingface.co/Amanvir/$model/resolve/main/model.${file##*.}" "$file" "$digest"
    done < "$resources/weights.sha256"
}

has_weights() {
    while read -r _ file; do
        [[ -f $file ]] || return 1
    done < "$resources/weights.sha256"
    return 0
}

export PYTHONPATH="$resources/src" PYTHONDONTWRITEBYTECODE=1

case "${1:-}" in
    --download-weights)
        ensure_runtime
        download_weights
        echo "Weights ready"
        exit 0
        ;;
    --record)
        shift
        participant="${1:-me}"
        ensure_runtime
        download_weights
        echo "Starting recorder on http://localhost:8767..."
        exec .venv/bin/python -u -m silent_dive.record --participant "$participant"
        ;;
    --check)
        ensure_runtime
        if [[ ${SILENT_DIVE_AUTO_DOWNLOAD_WEIGHTS:-0} == 1 ]]; then
            download_weights
        fi
        has_weights || { echo "Lip-reader weights are missing. Run --download-weights or import weights first." >&2; exit 1; }
        echo "Loading lip reader..."
        exec .venv/bin/python -c 'from silent_dive.live import Tracker, load_reader, quick
from silent_dive.panel import build
assert build().is_file()
with Tracker():
    quick(*load_reader("default"), 5)
print("Reader OK")'
        ;;
esac

if ! has_weights; then
    if [[ ${SILENT_DIVE_AUTO_DOWNLOAD_WEIGHTS:-0} == 1 ]]; then
        ensure_runtime
        download_weights
    else
        echo "Lip-reader weights are not installed yet. Open Silent Dive to upload your own weights, download untuned base weights, or record & tune your own." >&2
        exit 1
    fi
else
    ensure_runtime
fi

echo "Loading lip reader..."
exec .venv/bin/python -u -m silent_dive.live "$@"
