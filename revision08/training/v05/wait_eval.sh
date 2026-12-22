#!/bin/bash
set -eu
while [ ! -f selection.json ];do sleep 5;done
python compare.py static --workers 3 > /tmp/static05
