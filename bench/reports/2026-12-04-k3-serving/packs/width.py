"""Width-specific geometry of the Flash EXLR8 gate/up unit."""

import os

WIDTH = int(os.environ.get("ERLLAMA_EXLR8_WIDTH", "3"))
if WIDTH not in (3, 4):
    raise ValueError(f"unsupported EXLR8 width {WIDTH}")
UNIT = 65536 * WIDTH
RANK_BYTES = 908066816 + (WIDTH - 3) * 288 * 8 * 2 * 65536
