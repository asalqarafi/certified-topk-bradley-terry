#!/bin/bash
# Download the two public data files used in the article into data/ and check their SHA-256.
#   Premier League 2023-24: football-data.co.uk (E0.csv)
#   MLB 2023: Retrosheet game logs (gl2023.zip -> GL2023.TXT)
# The information used here was obtained free of charge from and is copyrighted by Retrosheet.
# Interested parties may contact Retrosheet at https://www.retrosheet.org.
set -e
cd "$(dirname "$0")/.."
mkdir -p data
curl -fsSL -o data/E0_2324.csv https://www.football-data.co.uk/mmz4281/2324/E0.csv
T=$(mktemp -d "${TMPDIR:-.}/gl.XXXXXX")
curl -fsSL -o "$T/gl2023.zip" https://www.retrosheet.org/gamelogs/gl2023.zip
unzip -p "$T/gl2023.zip" > data/mlb_gl2023.txt
rm -rf "$T"
sha256sum -c <<'SUMS' || echo "WARNING: a source file changed since the article was computed (checksums above)."
b2e057b0ed959f198b0f63d2391c01239f3608e6de5db68edab3f88e04d07ff3  data/E0_2324.csv
866ff7c89c308112a2f0221203ce2692c5198752bdc9a661b0835a2040eedcc4  data/mlb_gl2023.txt
SUMS
