#!/usr/bin/env bash
set -euo pipefail

DIR="${1:-outputs/visualization_diffusion_ep0}"
FRAMERATE="${2:-30}"
OUTDIR="${3:-$DIR}"

mkdir -p "$OUTDIR"

shopt -s nullglob
files=("$DIR"/*_camera_frame_*.png)
if [ ${#files[@]} -eq 0 ]; then
  echo "No frame files found in $DIR"
  exit 1
fi

# collect unique camera names (e.g. left_camera, right_camera, topview_camera)
cams=$(for f in "${files[@]}"; do basename "$f" | sed -E 's/.*_([a-zA-Z0-9]+_camera)_frame_.*/\1/'; done | sort -u)

for cam in $cams; do
  echo "Processing camera: $cam"
  cam_files=("$DIR"/*_${cam}_frame_*.png)
  if [ ${#cam_files[@]} -eq 0 ]; then
    echo "  no files for $cam, skipping"
    continue
  fi
  # determine smallest frame index to set -start_number
  start=$(printf "%s\n" "${cam_files[@]}" | sed -E 's/.*_frame_([0-9]+)\.png/\1/' | sort -n | head -n1)
  first="${cam_files[0]}"
  template="${first%_frame_*}_frame_%d.png"
  out="$OUTDIR/${cam}_${FRAMERATE}hz.mp4"

  echo "  template: $template (start=$start) -> $out"
  ffmpeg -y -framerate "$FRAMERATE" -start_number "$start" -i "$template" -c:v libx264 -pix_fmt yuv420p "$out"
  echo "  saved: $out"
done

echo "All done." 
