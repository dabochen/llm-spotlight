/** WGSL shaders for the tile renderer.
 *
 * Vertex shader: emits a quad in NDC space, positioned/sized by per-tile
 *                uniforms (rect in CSS pixels) translated through the
 *                canvas size also in CSS pixels.
 *
 * Fragment shader: samples the tile's source storage buffer at the cell
 *                  containing this fragment's UV, picks a color via one of
 *                  three palettes (matching MatrixHeatmap exactly), and
 *                  writes the final pixel.
 *
 * One uniform buffer per tile per frame; one storage-buffer binding per
 * tile (the source tensor). Bind groups are recreated per draw — fine for
 * the ~60-150 visible tiles we'll have at peak.
 */

export const WGSL_TILE = /* wgsl */ `
struct TileU {
  // CSS-pixel rect inside the canvas where this tile draws.
  tile_rect: vec4<f32>,    // x, y, w, h           — bytes  0-16
  // CSS-pixel size of the canvas (its bounding rect). Same units as tile_rect.
  canvas_size: vec2<f32>,                          // bytes 16-24
  // Tensor shape (rows, cols).
  shape: vec2<u32>,                                // bytes 24-32
  // Colormap selector: 0 = activation (signed red/blue), 1 = weight
  // (signed green/pink), 2 = probability (single-hue 0→orange).
  scheme: u32,                                     // bytes 32-36
  // Normalization denominator. For "probability" we pre-set this to 1.0;
  // for signed schemes the JS side passes the tensor's per-frame absMax.
  abs_max: f32,                                    // bytes 36-40
  // Highlight cells / rows. Use -1 to mean "not active". Indices are in
  // cell space (i = row index within shape.x, j = col index within shape.y).
  hover_ij: vec2<i32>,                             // bytes 40-48
  select_ij: vec2<i32>,                            // bytes 48-56
  // bytes 56-68 reserved (formerly trace_ij + trace_row, removed with the
  // token-trace feature). Slots kept as padding to preserve the uniform
  // byte layout shared with the JS-side packer.
  _pad_trace_ij: vec2<i32>,                        // bytes 56-64
  _pad_trace_row: i32,                             // bytes 64-68
  contrib_count: u32,                              // bytes 68-72
  _pad0: vec2<u32>,                                // bytes 72-80   (align next 16)
  // Up to 4 contribution rects (i0, i1, j0, j1) in cell-index coords.
  // i0..i1 / j0..j1 are half-open; e.g. (3, 4, 0, 16) is row 3 of a (T, 16) tile.
  contrib_rects: array<vec4<i32>, 4>,              // bytes 80-144
};

@group(0) @binding(0) var<uniform> u: TileU;
@group(0) @binding(1) var<storage, read> tensor: array<f32>;

struct VOut {
  @builtin(position) pos: vec4<f32>,
  @location(0) uv: vec2<f32>,        // [0,1] across the tile rect
};

@vertex
fn vs(@builtin(vertex_index) vid: u32) -> VOut {
  // Two triangles forming the unit quad.
  var quad = array<vec2<f32>, 6>(
    vec2<f32>(0.0, 0.0),
    vec2<f32>(1.0, 0.0),
    vec2<f32>(0.0, 1.0),
    vec2<f32>(0.0, 1.0),
    vec2<f32>(1.0, 0.0),
    vec2<f32>(1.0, 1.0),
  );
  let q = quad[vid];
  // Map (q in 0..1) into the tile's CSS-pixel rect.
  let css = vec2<f32>(
    u.tile_rect.x + q.x * u.tile_rect.z,
    u.tile_rect.y + q.y * u.tile_rect.w,
  );
  // CSS pixels → NDC. Y flips: top-of-canvas = +1 in NDC.
  let ndc = vec2<f32>(
    (css.x / u.canvas_size.x) * 2.0 - 1.0,
    1.0 - (css.y / u.canvas_size.y) * 2.0,
  );
  var out: VOut;
  out.pos = vec4<f32>(ndc, 0.0, 1.0);
  out.uv = q;
  return out;
}

// -- Palettes (mirror MatrixHeatmap.tsx exactly) ----------------------------
// All channels are 0..255 in the constants and divided to 0..1 at the end.

fn lerp_rgb(a: vec3<f32>, b: vec3<f32>, t: f32) -> vec3<f32> {
  return mix(a, b, t);
}

fn color_signed(v: f32, abs_max: f32) -> vec3<f32> {
  let neutral = vec3<f32>(39.0, 39.0, 42.0);
  let pos     = vec3<f32>(239.0, 68.0, 68.0);
  let neg     = vec3<f32>(59.0, 130.0, 246.0);
  let denom = max(abs_max, 1e-12);
  let t = clamp(v / denom, -1.0, 1.0);
  let tip = select(neg, pos, t >= 0.0);
  return lerp_rgb(neutral, tip, abs(t)) / 255.0;
}

fn color_weight(v: f32, abs_max: f32) -> vec3<f32> {
  let neutral = vec3<f32>(39.0, 39.0, 42.0);
  let pos     = vec3<f32>(16.0, 185.0, 129.0);
  let neg     = vec3<f32>(217.0, 70.0, 239.0);
  let denom = max(abs_max, 1e-12);
  let t = clamp(v / denom, -1.0, 1.0);
  let tip = select(neg, pos, t >= 0.0);
  return lerp_rgb(neutral, tip, abs(t)) / 255.0;
}

fn color_probability(v: f32) -> vec3<f32> {
  let neutral = vec3<f32>(39.0, 39.0, 42.0);
  let pos     = vec3<f32>(251.0, 146.0, 60.0);
  let t = clamp(v, 0.0, 1.0);
  return lerp_rgb(neutral, pos, t) / 255.0;
}

// "Masked" cells (causal mask sentinel ≈ -inf) render as the background swatch.
const MASKED_RGB: vec3<f32> = vec3<f32>(26.0, 26.0, 31.0) / vec3<f32>(255.0);

// Highlight palette — match Canvas-2D MatrixHeatmap colors.
const HOVER_RGB:   vec3<f32> = vec3<f32>(255.0, 255.0, 255.0) / vec3<f32>(255.0);
const SELECT_RGB:  vec3<f32> = vec3<f32>(251.0, 191.0,  36.0) / vec3<f32>(255.0); // amber-400
const CONTRIB_RGB: vec3<f32> = vec3<f32>(251.0, 191.0,  36.0) / vec3<f32>(255.0); // amber-400 (same hue as select, used as tint)

/** True when (lu, lv) sits inside the outline ring of width t (in
 *  cell-local UV) around a unit cell. */
fn on_outline(local: vec2<f32>, t: f32) -> bool {
  return local.x < t || local.x > 1.0 - t
      || local.y < t || local.y > 1.0 - t;
}

@fragment
fn fs(@location(0) uv: vec2<f32>) -> @location(0) vec4<f32> {
  // Cell index for this fragment.
  let i = min(u32(floor(uv.y * f32(u.shape.x))), u.shape.x - 1u);
  let j = min(u32(floor(uv.x * f32(u.shape.y))), u.shape.y - 1u);
  let v = tensor[i * u.shape.y + j];

  // Base colour: masked if -inf / NaN / sentinel, else palette.
  var col: vec3<f32>;
  if (v != v || v <= -1.0e30) {
    col = MASKED_RGB;
  } else if (u.scheme == 0u) {
    col = color_signed(v, u.abs_max);
  } else if (u.scheme == 1u) {
    col = color_weight(v, u.abs_max);
  } else {
    col = color_probability(v);
  }

  // Cell-local UV (0..1 across THIS cell), and outline thickness expressed
  // in cell-local units. We aim for ~1 CSS px stroke regardless of cell size,
  // capped to a max so very tiny cells still get a visible ring.
  let cell_w_px = u.tile_rect.z / f32(u.shape.y);
  let cell_h_px = u.tile_rect.w / f32(u.shape.x);
  let cell_min_px = max(1.0, min(cell_w_px, cell_h_px));
  let local = vec2<f32>(
    uv.x * f32(u.shape.y) - f32(j),
    uv.y * f32(u.shape.x) - f32(i),
  );
  let t_px = 1.0 / cell_min_px;     // 1px outline in local UV
  let t_thin = clamp(t_px, 0.05, 0.5);
  let t_thick = clamp(t_px * 2.0, 0.08, 0.5);

  // Contribution overlays: amber tint inside each rect + amber stroke at the
  // rect's outer edge. These mark the cells in input tiles that produced
  // the cell currently hovered on a panel's output (per-op semantics — see
  // computeContributions on the JS side). Drawn first so hover/select sit
  // on top.
  for (var k: u32 = 0u; k < u.contrib_count; k = k + 1u) {
    let r = u.contrib_rects[k];   // (i0, i1, j0, j1) in cell coords
    if (i32(i) >= r.x && i32(i) < r.y && i32(j) >= r.z && i32(j) < r.w) {
      // Tint
      col = mix(col, CONTRIB_RGB, 0.18);
      // Outer-edge stroke. UV bounds of the rect within the tile:
      let ru0 = f32(r.z) / f32(u.shape.y);   // x min in UV
      let ru1 = f32(r.w) / f32(u.shape.y);
      let rv0 = f32(r.x) / f32(u.shape.x);   // y min in UV
      let rv1 = f32(r.y) / f32(u.shape.x);
      let rect_w_px = max(1.0, (ru1 - ru0) * u.tile_rect.z);
      let rect_h_px = max(1.0, (rv1 - rv0) * u.tile_rect.w);
      let tx = clamp(1.0 / rect_w_px, 0.005, 0.5);
      let ty = clamp(1.0 / rect_h_px, 0.005, 0.5);
      let lu = (uv.x - ru0) / max(1.0e-6, ru1 - ru0);
      let lv = (uv.y - rv0) / max(1.0e-6, rv1 - rv0);
      if (lu < tx || lu > 1.0 - tx || lv < ty || lv > 1.0 - ty) {
        col = mix(col, CONTRIB_RGB, 0.65);
      }
    }
  }

  // Hover: thin white outline on the hovered cell.
  if (u.hover_ij.x >= 0
      && i32(i) == u.hover_ij.x
      && i32(j) == u.hover_ij.y
      && on_outline(local, t_thin)) {
    col = mix(col, HOVER_RGB, 0.7);
  }
  // Selection: thick amber outline (drawn last so it sits on top).
  if (u.select_ij.x >= 0
      && i32(i) == u.select_ij.x
      && i32(j) == u.select_ij.y
      && on_outline(local, t_thick)) {
    col = SELECT_RGB;
  }

  return vec4<f32>(col, 1.0);
}
`;
