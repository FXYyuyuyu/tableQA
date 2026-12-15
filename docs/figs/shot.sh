#!/bin/sh
# 用 headless Chrome 把 *.render.html 按精确画布尺寸截成 3 倍分辨率 PNG
set -e
for spec in "fig3_1 900 308" "fig3_2 900 400" "fig3_3 900 472" "fig3_4 900 320"; do
  set -- $spec
  google-chrome --headless=new --disable-gpu --no-sandbox --hide-scrollbars \
    --force-device-scale-factor=3 --window-size="$2,$3" \
    --screenshot="$1.png" "file://$PWD/$1.render.html" >/dev/null 2>&1
  echo "shot $1"
done
