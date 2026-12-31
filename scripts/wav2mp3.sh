#!/usr/bin/env bash
# Convert WAV file(s) to MP3 using ffmpeg (or lame as a fallback).
#
# Usage:
#   scripts/wav2mp3.sh [options] input.wav [more.wav ...]
#   scripts/wav2mp3.sh [options] -d input_dir
#
# Options:
#   -d DIR        Convert every *.wav in DIR (recursively) to MP3.
#   -o PATH       Output file (single input) or output directory (multiple inputs).
#                 Default: alongside the input, with a .mp3 extension.
#   -b KBPS       MP3 bitrate in kbps (default: 192).
#   -q            Quiet mode; only errors are printed.
#   -h            Show this help.
#
# Examples:
#   scripts/wav2mp3.sh audio.wav
#   scripts/wav2mp3.sh -b 128 -o out/ audio.wav more.wav
#   scripts/wav2mp3.sh -d recordings/ -o mp3/

set -euo pipefail

BITRATE=192
OUTPUT=""
QUIET=0
INPUT_DIR=""
INPUTS=()

usage() {
  sed -n '2,17p' "$0" | sed 's/^# \{0,1\}//'
}

die() {
  printf 'wav2mp3: %s\n' "$*" >&2
  exit 1
}

while getopts ':d:o:b:qh' opt; do
  case "$opt" in
    d) INPUT_DIR="$OPTARG" ;;
    o) OUTPUT="$OPTARG" ;;
    b) BITRATE="$OPTARG" ;;
    q) QUIET=1 ;;
    h) usage; exit 0 ;;
    :) die "option -$OPTARG requires an argument" ;;
    \?) die "unknown option -$OPTARG (try -h)" ;;
  esac
done
shift $((OPTIND - 1))

if [[ -n "$INPUT_DIR" ]]; then
  [[ -d "$INPUT_DIR" ]] || die "not a directory: $INPUT_DIR"
  while IFS= read -r -d '' f; do
    INPUTS+=("$f")
  done < <(find "$INPUT_DIR" -type f -iname '*.wav' -print0 | sort -z)
  [[ ${#INPUTS[@]} -gt 0 ]] || die "no .wav files found in $INPUT_DIR"
else
  [[ $# -gt 0 ]] || { usage >&2; exit 1; }
  INPUTS=("$@")
fi

FFMPEG=$(command -v ffmpeg || true)
LAME=$(command -v lame || true)
if [[ -z "$FFMPEG" && -z "$LAME" ]]; then
  die "ffmpeg or lame is required but neither was found in PATH"
fi

encode_one() {
  local in="$1" out="$2"
  mkdir -p "$(dirname "$out")"
  if [[ -n "$FFMPEG" ]]; then
    "$FFMPEG" -hide_banner -loglevel error -y -i "$in" \
      -codec:a libmp3lame -b:a "${BITRATE}k" "$out"
  else
    "$LAME" -s --silent -b "$BITRATE" -- "$in" "$out"
  fi
  [[ $QUIET -eq 0 ]] && printf '%s -> %s\n' "$in" "$out"
}

total=${#INPUTS[@]}
converted=0

if [[ -n "$INPUT_DIR" ]]; then
  base=$(cd "$INPUT_DIR" && pwd)
  out_root="$OUTPUT"
  for in in "${INPUTS[@]}"; do
    rel="${in#"$base"/}"
    if [[ -n "$out_root" ]]; then
      out="$out_root/${rel%.*}.mp3"
    else
      out="${in%.*}.mp3"
    fi
    encode_one "$in" "$out"
    converted=$((converted + 1))
  done
else
  for in in "${INPUTS[@]}"; do
    [[ -f "$in" ]] || die "no such file: $in"
    if [[ -n "$OUTPUT" && ( $total -eq 1 ) && "$OUTPUT" != */ && "${OUTPUT,,}" == *.mp3 ]]; then
      out="$OUTPUT"
    elif [[ -n "$OUTPUT" ]]; then
      out="${OUTPUT%/}/$(basename "${in%.*}").mp3"
    else
      out="${in%.*}.mp3"
    fi
    encode_one "$in" "$out"
    converted=$((converted + 1))
  done
fi

[[ $QUIET -eq 0 ]] && printf 'Converted %d file(s).\n' "$converted"
