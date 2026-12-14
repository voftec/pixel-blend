/* PixelBlend Web Worker — 100% local pixel-level inpainting & color-range engine */

// Precomputed sRGB -> Linear LUT
const SRGB_TO_LIN = new Float32Array(256);
for (let i = 0; i < 256; i++) {
  const c = i / 255;
  SRGB_TO_LIN[i] = c <= 0.04045 ? c / 12.92 : Math.pow((c + 0.055) / 1.055, 2.4);
}

function rgbToLab(r, g, b, out) {
  const rl = SRGB_TO_LIN[r];
  const gl = SRGB_TO_LIN[g];
  const bl = SRGB_TO_LIN[b];

  // sRGB D65 -> XYZ
  let x = (rl * 0.4124564 + gl * 0.3575761 + bl * 0.1804375) / 0.95047;
  let y = (rl * 0.2126729 + gl * 0.7151522 + bl * 0.0721750);
  let z = (rl * 0.0193339 + gl * 0.1191920 + bl * 0.9503041) / 1.08883;

  const e = 0.008856;
  const k = 7.787;
  x = x > e ? Math.cbrt(x) : (k * x + 16 / 116);
  y = y > e ? Math.cbrt(y) : (k * y + 16 / 116);
  z = z > e ? Math.cbrt(z) : (k * z + 16 / 116);

  out[0] = 116 * y - 16;
  out[1] = 500 * (x - y);
  out[2] = 200 * (y - z);
}

function labDistSq(l1, a1, b1, l2, a2, b2, ignoreLuma) {
  const dl = (l1 - l2) * (ignoreLuma ? 0.42 : 1.0);
  const da = a1 - a2;
  const db = b1 - b2;
  return dl * dl + da * da + db * db;
}

/* Binary Min-Heap for Fast Marching */
class MinHeap {
  constructor() {
    this.keys = [];
    this.vals = [];
  }
  get size() {
    return this.keys.length;
  }
  push(key, val) {
    const keys = this.keys;
    const vals = this.vals;
    let i = keys.length;
    keys.push(key);
    vals.push(val);
    while (i > 0) {
      const p = (i - 1) >> 1;
      if (keys[p] <= key) break;
      keys[i] = keys[p];
      vals[i] = vals[p];
      i = p;
    }
    keys[i] = key;
    vals[i] = val;
  }
  pop() {
    const keys = this.keys;
    const vals = this.vals;
    const topVal = vals[0];
    const lastKey = keys.pop();
    const lastVal = vals.pop();
    const n = keys.length;
    if (n > 0) {
      let i = 0;
      const half = n >> 1;
      while (i < half) {
        let c = (i << 1) + 1;
        const r = c + 1;
        if (r < n && keys[r] < keys[c]) c = r;
        if (lastKey <= keys[c]) break;
        keys[i] = keys[c];
        vals[i] = vals[c];
        i = c;
      }
      keys[i] = lastKey;
      vals[i] = lastVal;
    }
    return topVal;
  }
}

/* Separable Box Blur on a single-channel Float32Array */
function boxBlurFloat(src, w, h, radius) {
  if (radius <= 0) return new Float32Array(src);
  const tmp = new Float32Array(w * h);
  const dst = new Float32Array(w * h);
  const r = Math.min(radius, Math.max(w, h) - 1);
  const win = 2 * r + 1;

  // Horizontal pass
  for (let y = 0; y < h; y++) {
    const row = y * w;
    let sum = 0;
    for (let dx = -r; dx <= r; dx++) {
      const sx = dx < 0 ? 0 : dx >= w ? w - 1 : dx;
      sum += src[row + sx];
    }
    tmp[row] = sum / win;
    for (let x = 1; x < w; x++) {
      const addX = x + r >= w ? w - 1 : x + r;
      const subX = x - r - 1 < 0 ? 0 : x - r - 1;
      sum += src[row + addX] - src[row + subX];
      tmp[row + x] = sum / win;
    }
  }

  // Vertical pass
  for (let x = 0; x < w; x++) {
    let sum = 0;
    for (let dy = -r; dy <= r; dy++) {
      const sy = dy < 0 ? 0 : dy >= h ? h - 1 : dy;
      sum += tmp[sy * w + x];
    }
    dst[x] = sum / win;
    for (let y = 1; y < h; y++) {
      const addY = y + r >= h ? h - 1 : y + r;
      const subY = y - r - 1 < 0 ? 0 : y - r - 1;
      sum += tmp[addY * w + x] - tmp[subY * w + x];
      dst[y * w + x] = sum / win;
    }
  }

  return dst;
}

/* Dilate binary mask by `radius` pixels using squared Euclidean distance */
function dilateMask(mask, w, h, radius) {
  if (radius <= 0) return new Uint8Array(mask);
  const out = new Uint8Array(w * h);
  const r2 = radius * radius;
  const offsets = [];
  for (let dy = -radius; dy <= radius; dy++) {
    for (let dx = -radius; dx <= radius; dx++) {
      if (dx * dx + dy * dy <= r2) offsets.push([dx, dy]);
    }
  }
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      if (mask[y * w + x]) {
        for (let k = 0; k < offsets.length; k++) {
          const nx = x + offsets[k][0];
          const ny = y + offsets[k][1];
          if (nx >= 0 && nx < w && ny >= 0 && ny < h) {
            out[ny * w + nx] = 1;
          }
        }
      }
    }
  }
  return out;
}

/* Eikonal equation solver for Fast Marching */
function solveEikonal(x1, y1, x2, y2, w, h, T, state) {
  const f1 = (x1 >= 0 && x1 < w && y1 >= 0 && y1 < h && state[y1 * w + x1] === 0) ? T[y1 * w + x1] : 1e9;
  const f2 = (x2 >= 0 && x2 < w && y2 >= 0 && y2 < h && state[y2 * w + x2] === 0) ? T[y2 * w + x2] : 1e9;

  if (f1 < 1e8 && f2 < 1e8) {
    const diff = f1 - f2;
    const disc = 2 - diff * diff;
    if (disc >= 0) {
      return 0.5 * (f1 + f2 + Math.sqrt(disc));
    }
    return Math.min(f1, f2) + 1;
  }
  if (f1 < 1e8) return f1 + 1;
  if (f2 < 1e8) return f2 + 1;
  return 1e9;
}

/* Telea-style Fast Marching Inpainting on sub-image */
function fastMarchingInpaint(R, G, B, validMask, w, h, onProgress) {
  // validMask: 1 = masked (to fill), 0 = known
  const n = w * h;
  const state = new Uint8Array(n); // 0 = KNOWN, 1 = BAND, 2 = UNKNOWN
  const T = new Float32Array(n);
  const heap = new MinHeap();
  let unknownCount = 0;

  for (let i = 0; i < n; i++) {
    if (validMask[i]) {
      state[i] = 2;
      T[i] = 1e9;
      unknownCount++;
    } else {
      state[i] = 0;
      T[i] = 0;
    }
  }

  if (unknownCount === 0) return { T, maxDist: 0 };

  // Seed initial BAND (unknown pixels adjacent to known)
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      const idx = y * w + x;
      if (state[idx] !== 2) continue;
      if (
        (x > 0 && state[idx - 1] === 0) ||
        (x < w - 1 && state[idx + 1] === 0) ||
        (y > 0 && state[idx - w] === 0) ||
        (y < h - 1 && state[idx + w] === 0)
      ) {
        state[idx] = 1;
        T[idx] = 1;
        heap.push(1, idx);
      }
    }
  }

  const radius = 4;
  let processed = 0;
  let maxDist = 1;
  const dirs = [[-1, 0], [1, 0], [0, -1], [0, 1]];

  while (heap.size > 0) {
    const idx = heap.pop();
    if (state[idx] === 0) continue;
    state[idx] = 0;
    processed++;

    const x = idx % w;
    const y = (idx - x) / w;
    const tCur = T[idx];
    if (tCur > maxDist && tCur < 1e7) maxDist = tCur;

    // Estimate normal of T at (x, y)
    let gx = 0, gy = 0;
    const hasL = x > 0 && state[idx - 1] === 0;
    const hasR = x < w - 1 && state[idx + 1] === 0;
    const hasU = y > 0 && state[idx - w] === 0;
    const hasD = y < h - 1 && state[idx + w] === 0;
    if (hasL && hasR) gx = 0.5 * (T[idx + 1] - T[idx - 1]);
    else if (hasR) gx = T[idx + 1] - tCur;
    else if (hasL) gx = tCur - T[idx - 1];
    if (hasU && hasD) gy = 0.5 * (T[idx + w] - T[idx - w]);
    else if (hasD) gy = T[idx + w] - tCur;
    else if (hasU) gy = tCur - T[idx - w];

    let sumR = 0, sumG = 0, sumB = 0, sumW = 0;
    let minR = 255, minG = 255, minB = 255;
    let maxR = 0, maxG = 0, maxB = 0;

    const y0 = Math.max(0, y - radius);
    const y1 = Math.min(h - 1, y + radius);
    const x0 = Math.max(0, x - radius);
    const x1 = Math.min(w - 1, x + radius);

    for (let ny = y0; ny <= y1; ny++) {
      const dy = y - ny;
      const row = ny * w;
      for (let nx = x0; nx <= x1; nx++) {
        const nIdx = row + nx;
        if (state[nIdx] !== 0 || nIdx === idx) continue;
        const dx = x - nx;
        const d2 = dx * dx + dy * dy;
        if (d2 > radius * radius || d2 === 0) continue;

        const dist = Math.sqrt(d2);
        const dirDot = Math.abs(dx * gx + dy * gy) / dist;
        const wDir = dirDot > 1e-4 ? dirDot : 1e-4;
        const wDst = 1.0 / (d2 * dist);
        const wLev = 1.0 / (1.0 + Math.abs(tCur - T[nIdx]));
        const weight = wDir * wDst * wLev;

        const qr = R[nIdx];
        const qg = G[nIdx];
        const qb = B[nIdx];

        if (qr < minR) minR = qr;
        if (qg < minG) minG = qg;
        if (qb < minB) minB = qb;
        if (qr > maxR) maxR = qr;
        if (qg > maxG) maxG = qg;
        if (qb > maxB) maxB = qb;

        sumR += weight * qr;
        sumG += weight * qg;
        sumB += weight * qb;
        sumW += weight;
      }
    }

    if (sumW > 0) {
      R[idx] = Math.max(minR, Math.min(maxR, sumR / sumW));
      G[idx] = Math.max(minG, Math.min(maxG, sumG / sumW));
      B[idx] = Math.max(minB, Math.min(maxB, sumB / sumW));
    }

    // Update 4-connected neighbors
    for (let d = 0; d < 4; d++) {
      const nx = x + dirs[d][0];
      const ny = y + dirs[d][1];
      if (nx < 0 || nx >= w || ny < 0 || ny >= h) continue;
      const nIdx = ny * w + nx;
      if (state[nIdx] === 0) continue;

      const t1 = solveEikonal(nx - 1, ny, nx, ny - 1, w, h, T, state);
      const t2 = solveEikonal(nx + 1, ny, nx, ny - 1, w, h, T, state);
      const t3 = solveEikonal(nx - 1, ny, nx, ny + 1, w, h, T, state);
      const t4 = solveEikonal(nx + 1, ny, nx, ny + 1, w, h, T, state);
      const tNew = Math.min(t1, t2, t3, t4);

      if (tNew < T[nIdx]) {
        T[nIdx] = tNew;
        state[nIdx] = 1;
        heap.push(tNew, nIdx);
      }
    }

    if (onProgress && (processed & 2047) === 0) {
      onProgress(processed / unknownCount);
    }
  }

  return { T, maxDist };
}

/* Successive Over-Relaxation (Harmonic / Poisson-like smooth diffusion) */
function harmonicRelax(R, G, B, validMask, w, h, iterations, onProgress) {
  // Collect list of masked pixel indices for fast iteration
  const maskedIndices = [];
  for (let y = 1; y < h - 1; y++) {
    const row = y * w;
    for (let x = 1; x < w - 1; x++) {
      if (validMask[row + x]) maskedIndices.push(row + x);
    }
  }
  const mLen = maskedIndices.length;
  if (mLen === 0) return;

  const omega = 1.68;
  for (let iter = 0; iter < iterations; iter++) {
    for (let k = 0; k < mLen; k++) {
      const idx = maskedIndices[k];
      const avgR = 0.25 * (R[idx - 1] + R[idx + 1] + R[idx - w] + R[idx + w]);
      const avgG = 0.25 * (G[idx - 1] + G[idx + 1] + G[idx - w] + G[idx + w]);
      const avgB = 0.25 * (B[idx - 1] + B[idx + 1] + B[idx - w] + B[idx + w]);

      R[idx] = R[idx] + omega * (avgR - R[idx]);
      G[idx] = G[idx] + omega * (avgG - G[idx]);
      B[idx] = B[idx] + omega * (avgB - B[idx]);
    }
    if (onProgress && (iter & 7) === 0) {
      onProgress(iter / iterations);
    }
  }
}

/* Local Micro-Texture & Camera Grain Transfer from nearby KNOWN pixels */
function applyLocalTexture(R, G, B, origR, origG, origB, validMask, w, h, strength) {
  if (strength <= 0.01) return;

  // Mask-aware low-pass blur so masked object colors never contaminate neighbor high-pass residuals
  const n = w * h;
  const knownW = new Float32Array(n);
  const mR = new Float32Array(n);
  const mG = new Float32Array(n);
  const mB = new Float32Array(n);
  for (let i = 0; i < n; i++) {
    if (!validMask[i]) {
      knownW[i] = 1;
      mR[i] = origR[i];
      mG[i] = origG[i];
      mB[i] = origB[i];
    }
  }
  const bW = boxBlurFloat(knownW, w, h, 3);
  const bR = boxBlurFloat(mR, w, h, 3);
  const bG = boxBlurFloat(mG, w, h, 3);
  const bB = boxBlurFloat(mB, w, h, 3);

  const hiR = new Float32Array(n);
  const hiG = new Float32Array(n);
  const hiB = new Float32Array(n);

  // Build list of clean known ring pixels near the mask (5..26px away so edge transitions never bleed)
  const nearRing = dilateMask(validMask, w, h, 26);
  const innerGuard = dilateMask(validMask, w, h, 5);
  const donorCoords = [];
  for (let y = 3; y < h - 3; y++) {
    const row = y * w;
    for (let x = 3; x < w - 3; x++) {
      const idx = row + x;
      if (!validMask[idx] && nearRing[idx] && !innerGuard[idx] && bW[idx] > 0.85) {
        const invW = 1 / bW[idx];
        const dr = origR[idx] - bR[idx] * invW;
        const dg = origG[idx] - bG[idx] * invW;
        const db = origB[idx] - bB[idx] * invW;
        // Skip strong structural edges (e.g. silhouette borders) so only fine grain/pores transfer
        if (Math.abs(dr) + Math.abs(dg) + Math.abs(db) < 36) {
          hiR[idx] = dr;
          hiG[idx] = dg;
          hiB[idx] = db;
          donorCoords.push(x, y);
        }
      }
    }
  }

  const numDonors = donorCoords.length >> 1;
  if (numDonors < 16) return;

  // Deterministic tile-coherent sampling: copy small overlapping 11x11 micro-texture patches
  // from nearby known pixels so grain/pores have natural spatial correlation.
  const tile = 11;
  const half = 5;
  const cols = Math.ceil(w / tile) + 1;
  const rows = Math.ceil(h / tile) + 1;

  // Deterministic hash helper
  function hash2(ix, iy) {
    let n = (ix * 374761393 + iy * 668265263) ^ 0x5bf03635;
    n = Math.imul(n ^ (n >>> 13), 1274126177);
    return ((n ^ (n >>> 16)) >>> 0) / 4294967296;
  }

  // Pick a nearby donor anchor for each tile cell
  const anchorX = new Int32Array(cols * rows);
  const anchorY = new Int32Array(cols * rows);

  for (let ty = 0; ty < rows; ty++) {
    for (let tx = 0; tx < cols; tx++) {
      const cx = tx * tile + half;
      const cy = ty * tile + half;
      // Find closest donor from 24 random candidates
      let bestX = donorCoords[0];
      let bestY = donorCoords[1];
      let bestD = 1e12;
      for (let s = 0; s < 24; s++) {
        const pick = Math.floor(hash2(tx * 31 + s, ty * 17 + s * 7) * numDonors);
        const dx = donorCoords[pick * 2];
        const dy = donorCoords[pick * 2 + 1];
        const d2 = (dx - cx) * (dx - cx) + (dy - cy) * (dy - cy);
        if (d2 < bestD) {
          bestD = d2;
          bestX = dx;
          bestY = dy;
        }
      }
      anchorX[ty * cols + tx] = bestX;
      anchorY[ty * cols + tx] = bestY;
    }
  }

  // Bilinearly blend micro-texture from surrounding tile anchors to avoid any grid seam
  for (let y = 0; y < h; y++) {
    const ty = Math.floor(y / tile);
    const fy = (y % tile) / tile;
    const wy0 = 1 - fy;
    const wy1 = fy;
    const row = y * w;

    for (let x = 0; x < w; x++) {
      const idx = row + x;
      if (!validMask[idx]) continue;

      const tx = Math.floor(x / tile);
      const fx = (x % tile) / tile;
      const wx0 = 1 - fx;
      const wx1 = fx;

      let dR = 0, dG = 0, dB = 0, wSum = 0;

      for (let oy = 0; oy <= 1; oy++) {
        const cty = Math.min(rows - 1, ty + oy);
        const wy = oy === 0 ? wy0 : wy1;
        const localY = (y - cty * tile);
        for (let ox = 0; ox <= 1; ox++) {
          const ctx = Math.min(cols - 1, tx + ox);
          const wx = ox === 0 ? wx0 : wx1;
          const localX = (x - ctx * tile);

          const cIdx = cty * cols + ctx;
          const sx = anchorX[cIdx] + localX;
          const sy = anchorY[cIdx] + localY;
          if (sx >= 0 && sx < w && sy >= 0 && sy < h) {
            const sIdx = sy * w + sx;
            if (!validMask[sIdx]) {
              const wt = wx * wy;
              dR += wt * hiR[sIdx];
              dG += wt * hiG[sIdx];
              dB += wt * hiB[sIdx];
              wSum += wt;
            }
          }
        }
      }

      if (wSum > 0.05) {
        const scale = strength / wSum;
        R[idx] = Math.max(0, Math.min(255, R[idx] + dR * scale));
        G[idx] = Math.max(0, Math.min(255, G[idx] + dG * scale));
        B[idx] = Math.max(0, Math.min(255, B[idx] + dB * scale));
      }
    }
  }
}

/* Algorithm 2: PatchMatch-inspired Exemplar Inpainting with Harmonic Tone Adaptation */
function patchTextureInpaint(R, G, B, origR, origG, origB, validMask, w, h, textureStrength, onProgress) {
  // 1. Initialize with Fast Marching + Harmonic lighting base
  const { maxDist } = fastMarchingInpaint(R, G, B, validMask, w, h, (p) => onProgress(p * 0.25));
  const relaxIters = Math.min(120, Math.max(30, Math.round(maxDist * 2.5)));
  harmonicRelax(R, G, B, validMask, w, h, relaxIters, (p) => onProgress(0.25 + p * 0.25));

  // Save smooth harmonic lighting base for tone adaptation
  const baseR = new Float32Array(R);
  const baseG = new Float32Array(G);
  const baseB = new Float32Array(B);

  const pRad = 3; // 7x7 patch
  const validSource = new Uint8Array(w * h);
  const sourceList = [];

  // Mark pixels whose entire 7x7 neighborhood is KNOWN
  for (let y = pRad; y < h - pRad; y++) {
    for (let x = pRad; x < w - pRad; x++) {
      let ok = true;
      for (let dy = -pRad; dy <= pRad && ok; dy++) {
        const row = (y + dy) * w;
        for (let dx = -pRad; dx <= pRad; dx++) {
          if (validMask[row + x + dx]) {
            ok = false;
            break;
          }
        }
      }
      if (ok) {
        validSource[y * w + x] = 1;
        sourceList.push(x, y);
      }
    }
  }

  const numSources = sourceList.length >> 1;
  if (numSources < 20) {
    // Fallback to texture transfer if not enough clean source patches
    applyLocalTexture(R, G, B, origR, origG, origB, validMask, w, h, textureStrength);
    onProgress(1);
    return;
  }

  // Nearest-Neighbor Field (NNF) for masked pixels
  const nnX = new Int32Array(w * h);
  const nnY = new Int32Array(w * h);
  const nnD = new Float32Array(w * h);
  nnD.fill(1e18);

  let seed = 133791;
  function rand() {
    seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0;
    return seed / 4294967296;
  }

  function patchDist(tx, ty, sx, sy) {
    let err = 0;
    for (let dy = -pRad; dy <= pRad; dy++) {
      const tRow = (ty + dy) * w + tx;
      const sRow = (sy + dy) * w + sx;
      for (let dx = -pRad; dx <= pRad; dx++) {
        const ti = tRow + dx;
        const si = sRow + dx;
        const dr = R[ti] - origR[si];
        const dg = G[ti] - origG[si];
        const db = B[ti] - origB[si];
        err += dr * dr + dg * dg + db * db;
      }
    }
    return err;
  }

  // Random initialization of NNF for masked pixels
  const targetPixels = [];
  for (let y = pRad; y < h - pRad; y++) {
    for (let x = pRad; x < w - pRad; x++) {
      const idx = y * w + x;
      if (!validMask[idx]) continue;
      targetPixels.push(x, y);
      const pick = Math.floor(rand() * numSources);
      const sx = sourceList[pick * 2];
      const sy = sourceList[pick * 2 + 1];
      nnX[idx] = sx;
      nnY[idx] = sy;
      nnD[idx] = patchDist(x, y, sx, sy);
    }
  }

  const numTargets = targetPixels.length >> 1;
  const pmIters = 4;
  const maxSearchR = Math.max(24, Math.min(90, Math.max(w, h) >> 1));

  for (let iter = 0; iter < pmIters; iter++) {
    const reverse = (iter & 1) === 1;
    const start = reverse ? numTargets - 1 : 0;
    const end = reverse ? -1 : numTargets;
    const step = reverse ? -1 : 1;
    const dir = reverse ? 1 : -1;

    for (let t = start; t !== end; t += step) {
      const x = targetPixels[t * 2];
      const y = targetPixels[t * 2 + 1];
      const idx = y * w + x;
      let bestX = nnX[idx];
      let bestY = nnY[idx];
      let bestD = nnD[idx];

      // Propagate from horizontal neighbor
      const nx1 = x + dir;
      if (nx1 >= pRad && nx1 < w - pRad && validMask[y * w + nx1]) {
        const nIdx = y * w + nx1;
        const cx = nnX[nIdx] - dir;
        const cy = nnY[nIdx];
        if (cx >= pRad && cx < w - pRad && cy >= pRad && cy < h - pRad && validSource[cy * w + cx]) {
          const d = patchDist(x, y, cx, cy);
          if (d < bestD) { bestD = d; bestX = cx; bestY = cy; }
        }
      }

      // Propagate from vertical neighbor
      const ny1 = y + dir;
      if (ny1 >= pRad && ny1 < h - pRad && validMask[ny1 * w + x]) {
        const nIdx = ny1 * w + x;
        const cx = nnX[nIdx];
        const cy = nnY[nIdx] - dir;
        if (cx >= pRad && cx < w - pRad && cy >= pRad && cy < h - pRad && validSource[cy * w + cx]) {
          const d = patchDist(x, y, cx, cy);
          if (d < bestD) { bestD = d; bestX = cx; bestY = cy; }
        }
      }

      // Random search with exponentially decaying window
      for (let rad = maxSearchR; rad >= 2; rad = rad >> 1) {
        const cx = Math.max(pRad, Math.min(w - pRad - 1, Math.round(bestX + (rand() * 2 - 1) * rad)));
        const cy = Math.max(pRad, Math.min(h - pRad - 1, Math.round(bestY + (rand() * 2 - 1) * rad)));
        if (validSource[cy * w + cx]) {
          const d = patchDist(x, y, cx, cy);
          if (d < bestD) { bestD = d; bestX = cx; bestY = cy; }
        }
      }

      nnX[idx] = bestX;
      nnY[idx] = bestY;
      nnD[idx] = bestD;
    }

    // Reconstruct via patch voting
    const accR = new Float32Array(w * h);
    const accG = new Float32Array(w * h);
    const accB = new Float32Array(w * h);
    const accW = new Float32Array(w * h);

    for (let t = 0; t < numTargets; t++) {
      const x = targetPixels[t * 2];
      const y = targetPixels[t * 2 + 1];
      const idx = y * w + x;
      const sx = nnX[idx];
      const sy = nnY[idx];
      const wt = 1.0 / (1.0 + nnD[idx] * 0.0005);

      for (let dy = -pRad; dy <= pRad; dy++) {
        const tRow = (y + dy) * w + x;
        const sRow = (sy + dy) * w + sx;
        for (let dx = -pRad; dx <= pRad; dx++) {
          const ti = tRow + dx;
          if (!validMask[ti]) continue;
          const si = sRow + dx;
          accR[ti] += wt * origR[si];
          accG[ti] += wt * origG[si];
          accB[ti] += wt * origB[si];
          accW[ti] += wt;
        }
      }
    }

    for (let i = 0; i < w * h; i++) {
      if (validMask[i] && accW[i] > 0) {
        R[i] = accR[i] / accW[i];
        G[i] = accG[i] / accW[i];
        B[i] = accB[i] / accW[i];
      }
    }

    onProgress(0.5 + ((iter + 1) / pmIters) * 0.42);
  }

  // Tone adaptation: keep smooth lighting from harmonic base, transfer mid/high texture from PatchMatch
  const patchLowR = boxBlurFloat(R, w, h, 5);
  const patchLowG = boxBlurFloat(G, w, h, 5);
  const patchLowB = boxBlurFloat(B, w, h, 5);
  const blendTone = 0.55;
  const detailBoost = 0.4 + textureStrength * 0.85;

  for (let i = 0; i < w * h; i++) {
    if (!validMask[i]) continue;
    const hiR = (R[i] - patchLowR[i]) * detailBoost;
    const hiG = (G[i] - patchLowG[i]) * detailBoost;
    const hiB = (B[i] - patchLowB[i]) * detailBoost;
    const lowR = baseR[i] * blendTone + patchLowR[i] * (1 - blendTone);
    const lowG = baseG[i] * blendTone + patchLowG[i] * (1 - blendTone);
    const lowB = baseB[i] * blendTone + patchLowB[i] * (1 - blendTone);
    R[i] = Math.max(0, Math.min(255, lowR + hiR));
    G[i] = Math.max(0, Math.min(255, lowG + hiG));
    B[i] = Math.max(0, Math.min(255, lowB + hiB));
  }

  onProgress(1);
}

/* Algorithm 3: Pure Nearby Non-Matching Pixel Inverse-Distance Weighted Average */
function nearbyAverageInpaint(R, G, B, origR, origG, origB, validMask, w, h, textureStrength, onProgress) {
  // Compute boundary distance map via Fast Marching distance only
  const { T } = fastMarchingInpaint(R, G, B, validMask, w, h, (p) => onProgress(p * 0.25));

  const outR = new Float32Array(R);
  const outG = new Float32Array(G);
  const outB = new Float32Array(B);

  let maskedTotal = 0;
  for (let i = 0; i < w * h; i++) if (validMask[i]) maskedTotal++;
  let done = 0;

  for (let y = 0; y < h; y++) {
    const row = y * w;
    for (let x = 0; x < w; x++) {
      const idx = row + x;
      if (!validMask[idx]) continue;

      const dEst = Math.min(40, Math.max(4, Math.ceil(T[idx])));
      const rad = Math.min(54, Math.max(12, Math.round(dEst * 1.9)));
      const stride = rad > 26 ? 2 : 1;

      const y0 = Math.max(0, y - rad);
      const y1 = Math.min(h - 1, y + rad);
      const x0 = Math.max(0, x - rad);
      const x1 = Math.min(w - 1, x + rad);
      const r2 = rad * rad;

      let sumR = 0, sumG = 0, sumB = 0, sumW = 0;

      for (let ny = y0; ny <= y1; ny += stride) {
        const dy = y - ny;
        const nRow = ny * w;
        for (let nx = x0; nx <= x1; nx += stride) {
          const nIdx = nRow + nx;
          if (validMask[nIdx]) continue;
          const dx = x - nx;
          const d2 = dx * dx + dy * dy;
          if (d2 > r2 || d2 === 0) continue;
          const wt = 1.0 / (d2 * Math.sqrt(d2) + 1.0);
          sumR += wt * origR[nIdx];
          sumG += wt * origG[nIdx];
          sumB += wt * origB[nIdx];
          sumW += wt;
        }
      }

      if (sumW > 0) {
        outR[idx] = sumR / sumW;
        outG[idx] = sumG / sumW;
        outB[idx] = sumB / sumW;
      }

      done++;
      if ((done & 1023) === 0) {
        onProgress(0.25 + (done / maskedTotal) * 0.65);
      }
    }
  }

  R.set(outR);
  G.set(outG);
  B.set(outB);

  applyLocalTexture(R, G, B, origR, origG, origB, validMask, w, h, textureStrength);
  onProgress(1);
}

/* Worker message handler */
self.onmessage = function (e) {
  const {
    id,
    imageData,
    maskData,
    width,
    height,
    mode,
    expandPx,
    featherPx,
    textureStrength,
    excludePicked,
    pickedColors,
    tolerance,
    ignoreLuma
  } = e.data;

  try {
    // 1. Find bounding box of masked pixels
    let minX = width, minY = height, maxX = -1, maxY = -1;
    for (let y = 0; y < height; y++) {
      const row = y * width;
      for (let x = 0; x < width; x++) {
        if (maskData[row + x]) {
          if (x < minX) minX = x;
          if (x > maxX) maxX = x;
          if (y < minY) minY = y;
          if (y > maxY) maxY = y;
        }
      }
    }

    if (maxX < minX) {
      self.postMessage({ id, ok: true, empty: true });
      return;
    }

    const maskW = maxX - minX + 1;
    const maskH = maxY - minY + 1;
    const pad = Math.max(48, expandPx + featherPx + Math.min(64, Math.ceil(Math.max(maskW, maskH) * 0.5)));

    const bx0 = Math.max(0, minX - pad);
    const by0 = Math.max(0, minY - pad);
    const bx1 = Math.min(width - 1, maxX + pad);
    const by1 = Math.min(height - 1, maxY + pad);
    const bw = bx1 - bx0 + 1;
    const bh = by1 - by0 + 1;

    // 2. Extract sub-image & sub-mask
    const origR = new Float32Array(bw * bh);
    const origG = new Float32Array(bw * bh);
    const origB = new Float32Array(bw * bh);
    const subMask = new Uint8Array(bw * bh);

    for (let y = 0; y < bh; y++) {
      const srcY = by0 + y;
      const srcRow = srcY * width;
      const dstRow = y * bw;
      for (let x = 0; x < bw; x++) {
        const srcX = bx0 + x;
        const p4 = (srcRow + srcX) * 4;
        const dIdx = dstRow + x;
        origR[dIdx] = imageData[p4];
        origG[dIdx] = imageData[p4 + 1];
        origB[dIdx] = imageData[p4 + 2];
        subMask[dIdx] = maskData[srcRow + srcX] ? 1 : 0;
      }
    }

    // 3. Dilate mask to swallow anti-aliased edge fringes
    const workMask = dilateMask(subMask, bw, bh, expandPx);

    // 4. Exclude nearby boundary pixels that still match picked color(s)
    const sampleMask = new Uint8Array(workMask);
    if (excludePicked && pickedColors && pickedColors.length > 0) {
      const pickedLab = pickedColors.map((c) => {
        const lab = [0, 0, 0];
        rgbToLab(c.r, c.g, c.b, lab);
        return lab;
      });
      const ring = dilateMask(workMask, bw, bh, 4);
      const tolSq = (tolerance * 0.85) * (tolerance * 0.85);
      const tmpLab = [0, 0, 0];

      for (let i = 0; i < bw * bh; i++) {
        if (!workMask[i] && ring[i]) {
          rgbToLab(origR[i] | 0, origG[i] | 0, origB[i] | 0, tmpLab);
          for (let c = 0; c < pickedLab.length; c++) {
            const p = pickedLab[c];
            if (labDistSq(tmpLab[0], tmpLab[1], tmpLab[2], p[0], p[1], p[2], ignoreLuma) <= tolSq) {
              sampleMask[i] = 1;
              break;
            }
          }
        }
      }
    }

    const R = new Float32Array(origR);
    const G = new Float32Array(origG);
    const B = new Float32Array(origB);

    const report = (pct) => {
      self.postMessage({ id, progress: Math.max(0, Math.min(1, pct)) });
    };

    // 5. Run selected blending algorithm
    if (mode === 'patch') {
      patchTextureInpaint(R, G, B, origR, origG, origB, sampleMask, bw, bh, textureStrength, report);
    } else if (mode === 'average') {
      nearbyAverageInpaint(R, G, B, origR, origG, origB, sampleMask, bw, bh, textureStrength, report);
    } else {
      // Default: Smart Blend (Fast Marching + Harmonic Diffusion + Local Texture/Grain)
      const { maxDist } = fastMarchingInpaint(R, G, B, sampleMask, bw, bh, (p) => report(p * 0.42));
      const iters = Math.min(180, Math.max(45, Math.round(maxDist * 3.5)));
      harmonicRelax(R, G, B, sampleMask, bw, bh, iters, (p) => report(0.42 + p * 0.48));
      applyLocalTexture(R, G, B, origR, origG, origB, sampleMask, bw, bh, textureStrength);
      report(1);
    }

    // 6. Edge Feathering & Composite back to full ImageData buffer
    const alphaSrc = new Float32Array(bw * bh);
    for (let i = 0; i < bw * bh; i++) {
      alphaSrc[i] = sampleMask[i] ? 1.0 : 0.0;
    }
    const softAlpha = featherPx > 0 ? boxBlurFloat(alphaSrc, bw, bh, featherPx) : alphaSrc;

    const outBuffer = new Uint8ClampedArray(imageData.length);
    outBuffer.set(imageData);

    for (let y = 0; y < bh; y++) {
      const dstY = by0 + y;
      const dstRow = dstY * width;
      const sRow = y * bw;
      for (let x = 0; x < bw; x++) {
        const sIdx = sRow + x;
        let a = softAlpha[sIdx];
        if (a <= 0.001) continue;
        // Keep interior 100% replaced
        if (workMask[sIdx]) a = Math.max(a, 0.92);
        if (a > 1) a = 1;
        const inv = 1 - a;
        const p4 = (dstRow + bx0 + x) * 4;
        outBuffer[p4] = Math.round(R[sIdx] * a + origR[sIdx] * inv);
        outBuffer[p4 + 1] = Math.round(G[sIdx] * a + origG[sIdx] * inv);
        outBuffer[p4 + 2] = Math.round(B[sIdx] * a + origB[sIdx] * inv);
        outBuffer[p4 + 3] = imageData[p4 + 3];
      }
    }

    self.postMessage(
      { id, ok: true, resultBuffer: outBuffer.buffer },
      [outBuffer.buffer]
    );
  } catch (err) {
    self.postMessage({ id, ok: false, error: err && err.message ? err.message : String(err) });
  }
};
