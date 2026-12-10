#!/usr/bin/env bash
# 切换 sqlite-explorer MCP 当前挂载的数据库:
# 用法: scripts/mcp_use_db.sh <path-to-sqlite-file>
# 做的是"只读快照"而不是软链接 —— 即使 MCP 的 write_query 工具被误调用,
# 目标文件权限是 444,写入会直接失败,不会碰到 data/ 下的 gold 源文件。
set -euo pipefail
SRC="$1"
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DEST="$REPO_ROOT/.claude/active.sqlite"
[ -f "$SRC" ] || { echo "not found: $SRC" >&2; exit 1; }
rm -f "$DEST"
cp "$SRC" "$DEST"
chmod 444 "$DEST"
echo "active.sqlite -> $SRC (read-only snapshot)"
