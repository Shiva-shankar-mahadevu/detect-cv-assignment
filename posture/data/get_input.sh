#!/usr/bin/env bash
# Downloads the three free Mixkit clips and joins them into data/posture_input.mp4
# (1280x720, 23.976 fps, no audio). The clip sources and licence are in data/SOURCES.md.
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p clips tuning
get() { curl -fsSL -A "Mozilla/5.0" -o "$2" "https://assets.mixkit.co/videos/$1/$1-720.mp4"; }
get 48551 clips/clip1_pilates_lying_48551.mp4
get 44438 clips/clip2_squats_44438.mp4
get 52094 clips/clip3_deadlift_52094.mp4
get 43721 tuning/yoga_43721.mp4   # tuning only, not evaluated
get 43736 tuning/yoga_43736.mp4   # tuning only, not evaluated
printf "file 'clips/clip1_pilates_lying_48551.mp4'\nfile 'clips/clip2_squats_44438.mp4'\nfile 'clips/clip3_deadlift_52094.mp4'\n" > concat.txt
ffmpeg -v error -y -f concat -safe 0 -i concat.txt -an -c:v libx264 -pix_fmt yuv420p -crf 18 -r 24000/1001 posture_input.mp4
echo "Wrote data/posture_input.mp4"
