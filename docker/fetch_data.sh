#!/usr/bin/env bash
# Download the authors' occupancy grids (150 scenes) and ground-truth trajectories to <dir>.
set -euo pipefail
dir=${1:?usage: fetch_data.sh <dir>}
mkdir -p "$dir"
get() { # id file sha256
  if echo "$3  $dir/$2" | sha256sum -c --status - 2>/dev/null; then echo "$2: already there"; return; fi
  curl -fL --retry 3 -C - -o "$dir/$2" "https://drive.usercontent.google.com/download?id=$1&export=download&confirm=t"
  echo "$3  $dir/$2" | sha256sum -c -
}
get 1XD6hMEGta5bkULYLFcRV5SpSSEuZAgW8 tpvformer_occupancy_data.tar 0971690a838bdaec9c902d70022495665043c2fe4c8368f085ba3cbc539b4c0c
get 17qeE2xzRrvP-FsaLrlZ-9rtE97XQ1Z26 trajectory_groundtruth.tar 6d6180079ac48d5504bc17c6b1d79d062e9765211b3bf82423cd66a090814158
tar xzf "$dir/tpvformer_occupancy_data.tar" -C "$dir"
tar xf "$dir/trajectory_groundtruth.tar" -C "$dir"
