#!/bin/bash
# Runs in the user's Application Support folder. The signed bundle stays read-only.
set -euo pipefail
umask 077
resources=$(dirname "$0")
bin="$resources/../MacOS"
export SILENT_DIVE_HOME="$PWD" SILENT_DIVE_PANEL="$bin/panel"
mkdir -p vendor weights runs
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
repo ahaliassos/usr2 e9e9c94e8d827efbb28e9a4b9d5d2d97a583b129 e54c363b81b5d01aec252029568b4fe4d62bc82ae15faaeca398a9773cfac22a

while read -r digest file; do
    [[ -f $file ]] && continue
    echo "Downloading $file..."
    case $file in
        weights/chaplin.*) model=LRS3_V_WER19.1 ;;
        weights/lm.*) model=lm_en_subword ;;
    esac
    download "https://huggingface.co/Amanvir/$model/resolve/main/model.${file##*.}" "$file" "$digest"
done < "$resources/weights.sha256"

echo "Loading lip reader..."
export PYTHONPATH="$resources/src" PYTHONDONTWRITEBYTECODE=1
if [[ $1 == --check ]]; then
    exec .venv/bin/python -c 'from silent_dive.live import Tracker, load_reader, quick
from silent_dive.panel import build
assert build().is_file()
with Tracker():
    quick(*load_reader("default"), 5)
print("Reader OK")'
fi
exec .venv/bin/python -u -m silent_dive.live "$@"
