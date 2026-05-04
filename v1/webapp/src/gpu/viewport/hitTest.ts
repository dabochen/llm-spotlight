/** Pure spatial hit testing for the viewport.
 *
 * Tiles are non-overlapping in our layouts, so a linear scan is fine.
 * For ~60-150 tiles per pass, this is sub-microsecond. */

import type { HitResult, TileDescriptor } from "./types";

/** Find the tile + cell under the cursor (in canvas CSS-pixel coords).
 * Returns null if the cursor isn't over any tile. */
export function hitTest(
  cssX: number,
  cssY: number,
  tiles: TileDescriptor[],
): HitResult | null {
  for (const tile of tiles) {
    const r = tile.rect;
    if (cssX < r.x || cssX >= r.x + r.w) continue;
    if (cssY < r.y || cssY >= r.y + r.h) continue;
    const uvx = (cssX - r.x) / r.w;
    const uvy = (cssY - r.y) / r.h;
    const [rows, cols] = tile.shape;
    const j = Math.min(cols - 1, Math.max(0, Math.floor(uvx * cols)));
    const i = Math.min(rows - 1, Math.max(0, Math.floor(uvy * rows)));
    return { tile, cell: { i, j } };
  }
  return null;
}
