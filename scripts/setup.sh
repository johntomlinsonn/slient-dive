#!/bin/sh
# Fetches the pinned upstream repos (vendor/) and model weights (weights/). Both are git-ignored.
set -eu
cd "$(dirname "$0")/.."
mkdir -p vendor weights

repo() { # owner/name commit
  dir="vendor/$(basename "$1")"
  [ -d "$dir" ] || git clone -q "https://github.com/$1" "$dir"
  git -C "$dir" checkout -q "$2"
}
repo walidboulanouar/freefall 67d3757
repo amanvirparhar/chaplin 7aee1f8
repo mpc001/auto_avsr 182b628
repo ahaliassos/usr2 e9e9c94

hf() { # url-path file
  [ -f "weights/$2" ] || { curl -fL --retry 5 -C - -o "weights/$2.part" "https://huggingface.co/$1" && mv "weights/$2.part" "weights/$2"; }
}
drive() { # id file. confirm=t accepts Google's "too large to scan for viruses" page; torch.load runs with weights_only.
  [ -f "weights/$2" ] && return
  curl -fsSL -C - -o "weights/$2.part" "https://drive.usercontent.google.com/download?id=$1&export=download&confirm=t"
  if head -c 15 "weights/$2.part" | grep -qi '<!doctype\|<html'; then
    rm "weights/$2.part"; echo "$2: Google Drive quota used up, run this again later" >&2; failed=1
  else
    mv "weights/$2.part" "weights/$2"
  fi
}
failed=0
hf Amanvir/LRS3_V_WER19.1/resolve/main/model.json chaplin.json
hf Amanvir/LRS3_V_WER19.1/resolve/main/model.pth chaplin.pth
hf Amanvir/lm_en_subword/resolve/main/model.json lm.json
hf Amanvir/lm_en_subword/resolve/main/model.pth lm.pth
drive 1r1kx7l9sWnDOCnaFHIGvOtzuhFyFA88_ auto_avsr.pth
drive 1LzFOTYu45zCLOHGVLQt7pMGjw6jmmo9Y usr2_huge.pth

# Freefall's native client, built outside its source tree so vendor/freefall stays clean.
if command -v swift >/dev/null; then
  swift build -c release --product freefall-client --package-path vendor/freefall/app --scratch-path "$PWD/vendor/freefall-build"
else
  echo "freefall-client: swift not found, skipped (install with: xcode-select --install)" >&2
fi
exit $failed
