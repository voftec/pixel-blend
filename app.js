/* PixelBlend — Main UI, Canvas Viewport, Selection Tools & Worker Bridge */
(() => {
  'use strict';

  const APP_VERSION = '1.0';
  const MAX_HISTORY = 20;

  // sRGB -> Linear LUT for perceptual Lab matching
  const SRGB_TO_LIN = new Float32Array(256);
  for (let i = 0; i < 256; i++) {
    const c = i / 255;
    SRGB_TO_LIN[i] = c <= 0.04045 ? c / 12.92 : Math.pow((c + 0.055) / 1.055, 2.4);
  }

  function rgbToLab(r, g, b, out) {
    const rl = SRGB_TO_LIN[r];
    const gl = SRGB_TO_LIN[g];
    const bl = SRGB_TO_LIN[b];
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

  function rgbToHex(r, g, b) {
    return '#' + [r, g, b].map((v) => v.toString(16).padStart(2, '0')).join('').toUpperCase();
  }

  // DOM References
  const el = {
    viewport: document.getElementById('viewport'),
    emptyState: document.getElementById('empty-state'),
    stageWrap: document.getElementById('stage-wrap'),
    stage: document.getElementById('stage'),
    canvasOriginal: document.getElementById('canvas-original'),
    canvasImage: document.getElementById('canvas-image'),
    canvasMask: document.getElementById('canvas-mask'),
    splitLine: document.getElementById('split-line'),
    splitHandle: document.getElementById('split-handle'),
    brushCursor: document.getElementById('brush-cursor'),
    colorHud: document.getElementById('color-hud'),
    colorHudSwatch: document.getElementById('color-hud-swatch'),
    colorHudText: document.getElementById('color-hud-text'),
    compareBadge: document.getElementById('compare-badge'),
    zoomLabel: document.getElementById('zoom-label'),
    processingOverlay: document.getElementById('processing-overlay'),
    processingText: document.getElementById('processing-text'),
    processingBar: document.getElementById('processing-bar'),
    sidebar: document.getElementById('sidebar'),
    btnTogglePanel: document.getElementById('btn-toggle-panel'),
    fileInput: document.getElementById('file-input'),
    fileInputEmpty: document.getElementById('file-input-empty'),
    btnDemo: document.getElementById('btn-demo'),
    btnUndo: document.getElementById('btn-undo'),
    btnRedo: document.getElementById('btn-redo'),
    btnCompare: document.getElementById('btn-compare'),
    btnSplit: document.getElementById('btn-split'),
    btnExport: document.getElementById('btn-export'),
    btnBlend: document.getElementById('btn-blend'),
    btnClearMask: document.getElementById('btn-clear-mask'),
    btnClearColors: document.getElementById('btn-clear-colors'),
    btnZoomIn: document.getElementById('btn-zoom-in'),
    btnZoomOut: document.getElementById('btn-zoom-out'),
    btnZoomFit: document.getElementById('btn-zoom-fit'),
    toolBtns: document.querySelectorAll('.tool-btn'),
    toolTip: document.getElementById('tool-tip'),
    maskCount: document.getElementById('mask-count'),
    colorSwatches: document.getElementById('color-swatches'),
    rangeTolerance: document.getElementById('range-tolerance'),
    valTolerance: document.getElementById('val-tolerance'),
    rangeExpand: document.getElementById('range-expand'),
    valExpand: document.getElementById('val-expand'),
    rangeBrush: document.getElementById('range-brush'),
    valBrush: document.getElementById('val-brush'),
    chkIgnoreLuma: document.getElementById('chk-ignore-luma'),
    chkAutoBlend: document.getElementById('chk-auto-blend'),
    modePills: document.querySelectorAll('.mode-pill'),
    rangeTexture: document.getElementById('range-texture'),
    valTexture: document.getElementById('val-texture'),
    rangeFeather: document.getElementById('range-feather'),
    valFeather: document.getElementById('val-feather'),
    chkExcludePicked: document.getElementById('chk-exclude-picked'),
    fmtBtns: document.querySelectorAll('.fmt-btn'),
    imageMeta: document.getElementById('image-meta'),
    toast: document.getElementById('toast')
  };

  const ctxOrig = el.canvasOriginal.getContext('2d', { willReadFrequently: true });
  const ctxImg = el.canvasImage.getContext('2d', { willReadFrequently: true });
  const ctxMask = el.canvasMask.getContext('2d', { willReadFrequently: true });

  const TOOL_TIPS = {
    wand: 'Tap any unwanted color on the photo to select that contiguous region.',
    'color-brush': 'Paint over an area to select ONLY pixels matching your picked color(s).',
    brush: 'Freely paint pixels into the selection mask.',
    eraser: 'Erase pixels from the selection mask.',
    pan: 'Drag to move around the zoomed image. Pinch with two fingers to zoom.'
  };

  // App State
  const state = {
    loaded: false,
    width: 0,
    height: 0,
    fileName: 'photo',
    imageData: null,      // Current Uint8ClampedArray (RGBA)
    mask: null,           // Uint8Array (0 or 1 per pixel)
    maskOverlayData: null,// ImageData for mask canvas
    maskPixelCount: 0,
    tool: 'wand',
    mode: 'smart',
    exportFormat: 'png',
    tolerance: 22,
    expandPx: 2,
    brushSize: 28,
    textureStrength: 0.55,
    featherPx: 2,
    ignoreLuma: true,
    autoBlend: false,
    excludePicked: true,
    pickedColors: [],     // [{ r, g, b, lab: [L,a,b], hex }]
    history: [],          // [{ imageData: Uint8ClampedArray, mask: Uint8Array }]
    historyIndex: -1,
    zoom: 1,
    panX: 0,
    panY: 0,
    splitActive: false,
    splitRatio: 0.5,
    comparing: false,
    processing: false,
    spaceDown: false
  };

  // Web Worker
  let worker = null;
  let jobCounter = 0;

  function ensureWorker() {
    if (!worker) {
      worker = new Worker('inpaint-worker.js?v=1');
    }
    return worker;
  }

  // Toast helper
  let toastTimer = null;
  function showToast(msg) {
    el.toast.textContent = msg;
    el.toast.classList.remove('hidden');
    clearTimeout(toastTimer);
    toastTimer = setTimeout(() => el.toast.classList.add('hidden'), 2400);
  }

  // Load image from HTMLImageElement or HTMLCanvasElement
  function loadImageSource(src, name = 'photo') {
    const w = src.naturalWidth || src.width;
    const h = src.naturalHeight || src.height;
    if (!w || !h) return;

    state.loaded = true;
    state.width = w;
    state.height = h;
    state.fileName = name.replace(/\.[^.]+$/, '') || 'photo';

    el.canvasOriginal.width = w;
    el.canvasOriginal.height = h;
    el.canvasImage.width = w;
    el.canvasImage.height = h;
    el.canvasMask.width = w;
    el.canvasMask.height = h;
    el.stage.style.width = w + 'px';
    el.stage.style.height = h + 'px';

    ctxOrig.clearRect(0, 0, w, h);
    ctxOrig.drawImage(src, 0, 0, w, h);
    ctxImg.clearRect(0, 0, w, h);
    ctxImg.drawImage(src, 0, 0, w, h);

    const imgData = ctxImg.getImageData(0, 0, w, h);
    state.imageData = new Uint8ClampedArray(imgData.data);
    state.mask = new Uint8Array(w * h);
    state.maskOverlayData = ctxMask.createImageData(w, h);
    state.maskPixelCount = 0;
    state.pickedColors = [];
    state.history = [];
    state.historyIndex = -1;
    state.splitActive = false;
    el.splitLine.classList.add('hidden');
    el.btnSplit.classList.remove('active');
    el.canvasImage.style.clipPath = '';

    ctxMask.clearRect(0, 0, w, h);

    pushHistory();
    renderSwatches();
    updateUIState();

    el.emptyState.classList.add('hidden');
    el.stageWrap.classList.remove('hidden');
    el.imageMeta.textContent = `${w} × ${h} px · 100% local`;

    fitToViewport();
    showToast(`Loaded ${w}×${h} image locally`);
  }

  function loadFile(file) {
    if (!file || !file.type.startsWith('image/')) {
      showToast('Please select a valid image file');
      return;
    }
    const url = URL.createObjectURL(file);
    const img = new Image();
    img.onload = () => {
      URL.revokeObjectURL(url);
      loadImageSource(img, file.name);
    };
    img.onerror = () => {
      URL.revokeObjectURL(url);
      showToast('Could not decode that image');
    };
    img.src = url;
  }

  // Generate a realistic synthetic demo photo (warm shaded surface + camera grain + contrasting strap & blemish)
  function loadDemoPhoto() {
    const w = 960;
    const h = 680;
    const c = document.createElement('canvas');
    c.width = w;
    c.height = h;
    const ctx = c.getContext('2d');

    // Soft studio background
    const bg = ctx.createLinearGradient(0, 0, w, h);
    bg.addColorStop(0, '#232836');
    bg.addColorStop(1, '#141720');
    ctx.fillStyle = bg;
    ctx.fillRect(0, 0, w, h);

    // Warm curved skin-like shaded surface (elliptical shoulder/arm shape)
    ctx.save();
    ctx.beginPath();
    ctx.ellipse(w * 0.5, h * 0.56, w * 0.41, h * 0.36, -0.06, 0, Math.PI * 2);
    ctx.clip();

    const grad = ctx.createRadialGradient(w * 0.42, h * 0.36, 40, w * 0.52, h * 0.58, w * 0.48);
    grad.addColorStop(0, '#ecc2a4');
    grad.addColorStop(0.45, '#d9a483');
    grad.addColorStop(0.82, '#b67d5e');
    grad.addColorStop(1, '#8b5a42');
    ctx.fillStyle = grad;
    ctx.fillRect(0, 0, w, h);

    // Add realistic natural sensor grain & fine skin micro-variation
    const id = ctx.getImageData(0, 0, w, h);
    const d = id.data;
    let s = 424242;
    const rnd = () => {
      s = (Math.imul(s, 1664525) + 1013904223) >>> 0;
      return (s / 4294967296) - 0.5;
    };
    for (let i = 0; i < d.length; i += 4) {
      const n = rnd() * 9;
      d[i] = Math.max(0, Math.min(255, d[i] + n));
      d[i + 1] = Math.max(0, Math.min(255, d[i + 1] + n * 0.92));
      d[i + 2] = Math.max(0, Math.min(255, d[i + 2] + n * 0.85));
    }
    ctx.putImageData(id, 0, 0);

    // Draw an unwanted dark blue fabric strap across the surface (with subtle shading)
    ctx.save();
    ctx.translate(w * 0.5, h * 0.5);
    ctx.rotate(-0.34);
    const strapGrad = ctx.createLinearGradient(0, -18, 0, 18);
    strapGrad.addColorStop(0, '#182b4d');
    strapGrad.addColorStop(0.5, '#254378');
    strapGrad.addColorStop(1, '#12213d');
    ctx.fillStyle = strapGrad;
    ctx.fillRect(-w * 0.45, -15, w * 0.9, 30);
    ctx.restore();

    // Draw a small unwanted red tag/ribbon piece on the right side
    ctx.save();
    ctx.translate(w * 0.68, h * 0.66);
    ctx.rotate(0.28);
    ctx.fillStyle = '#a82b3c';
    ctx.beginPath();
    ctx.roundRect(-36, -12, 72, 24, 6);
    ctx.fill();
    ctx.restore();

    ctx.restore();
    loadImageSource(c, 'demo-retouch.png');
  }

  // History management
  function pushHistory() {
    if (!state.loaded) return;
    if (state.historyIndex < state.history.length - 1) {
      state.history = state.history.slice(0, state.historyIndex + 1);
    }
    state.history.push({
      imageData: new Uint8ClampedArray(state.imageData),
      mask: new Uint8Array(state.mask)
    });
    if (state.history.length > MAX_HISTORY) {
      state.history.shift();
    }
    state.historyIndex = state.history.length - 1;
    updateUIState();
  }

  function restoreHistory(idx) {
    if (idx < 0 || idx >= state.history.length) return;
    state.historyIndex = idx;
    const snap = state.history[idx];
    state.imageData = new Uint8ClampedArray(snap.imageData);
    state.mask = new Uint8Array(snap.mask);

    const id = new ImageData(new Uint8ClampedArray(state.imageData), state.width, state.height);
    ctxImg.putImageData(id, 0, 0);
    renderMaskOverlay();
    updateUIState();
  }

  // Viewport Transform (Zoom & Pan)
  function applyTransform() {
    el.stage.style.transform = `translate(${state.panX}px, ${state.panY}px) scale(${state.zoom})`;
    el.zoomLabel.textContent = Math.round(state.zoom * 100) + '%';
    if (state.splitActive) updateSplitClip();
  }

  function fitToViewport() {
    if (!state.loaded) return;
    const rect = el.stageWrap.getBoundingClientRect();
    if (!rect.width || !rect.height) return;
    const pad = 24;
    const scale = Math.min(
      (rect.width - pad * 2) / state.width,
      (rect.height - pad * 2) / state.height,
      1.5
    );
    state.zoom = Math.max(0.1, scale);
    state.panX = (rect.width - state.width * state.zoom) * 0.5;
    state.panY = (rect.height - state.height * state.zoom) * 0.5;
    applyTransform();
  }

  function zoomAt(clientX, clientY, factor) {
    const rect = el.stageWrap.getBoundingClientRect();
    const vx = clientX - rect.left;
    const vy = clientY - rect.top;
    const oldZoom = state.zoom;
    const newZoom = Math.max(0.1, Math.min(12, oldZoom * factor));
    const ratio = newZoom / oldZoom;
    state.panX = vx - (vx - state.panX) * ratio;
    state.panY = vy - (vy - state.panY) * ratio;
    state.zoom = newZoom;
    applyTransform();
  }

  function clientToImage(clientX, clientY) {
    const rect = el.stageWrap.getBoundingClientRect();
    const ix = (clientX - rect.left - state.panX) / state.zoom;
    const iy = (clientY - rect.top - state.panY) / state.zoom;
    return { x: Math.floor(ix), y: Math.floor(iy) };
  }

  // Sample average RGB in a 3x3 window around (x, y) for noise-resistant picking
  function sampleColorAt(x, y) {
    const w = state.width;
    const h = state.height;
    let r = 0, g = 0, b = 0, cnt = 0;
    for (let dy = -1; dy <= 1; dy++) {
      const ny = y + dy;
      if (ny < 0 || ny >= h) continue;
      for (let dx = -1; dx <= 1; dx++) {
        const nx = x + dx;
        if (nx < 0 || nx >= w) continue;
        const p = (ny * w + nx) * 4;
        r += state.imageData[p];
        g += state.imageData[p + 1];
        b += state.imageData[p + 2];
        cnt++;
      }
    }
    if (!cnt) return null;
    const rr = Math.round(r / cnt);
    const gg = Math.round(g / cnt);
    const bb = Math.round(b / cnt);
    const lab = [0, 0, 0];
    rgbToLab(rr, gg, bb, lab);
    return { r: rr, g: gg, b: bb, lab, hex: rgbToHex(rr, gg, bb) };
  }

  function addPickedColor(color) {
    if (!color) return;
    // Avoid near-duplicate swatches
    const exists = state.pickedColors.some(
      (c) => labDistSq(c.lab[0], c.lab[1], c.lab[2], color.lab[0], color.lab[1], color.lab[2], false) < 25
    );
    if (!exists) {
      state.pickedColors.push(color);
      if (state.pickedColors.length > 8) state.pickedColors.shift();
      renderSwatches();
    }
  }

  function renderSwatches() {
    if (state.pickedColors.length === 0) {
      el.colorSwatches.innerHTML = '<span class="empty-swatches">Tap image with Color Wand to sample</span>';
      return;
    }
    el.colorSwatches.innerHTML = '';
    state.pickedColors.forEach((c, idx) => {
      const chip = document.createElement('span');
      chip.className = 'swatch-chip';
      chip.innerHTML = `<span class="swatch-dot" style="background:${c.hex}"></span><span>${c.hex}</span><button class="swatch-remove" data-idx="${idx}" title="Remove color">×</button>`;
      el.colorSwatches.appendChild(chip);
    });
  }

  // Render binary mask to overlay canvas
  function renderMaskOverlay() {
    if (!state.loaded) return;
    const mask = state.mask;
    const ov = state.maskOverlayData.data;
    const len = mask.length;
    let count = 0;

    for (let i = 0; i < len; i++) {
      const p4 = i << 2;
      if (mask[i]) {
        ov[p4] = 255;     // Vibrant magenta/pink highlight
        ov[p4 + 1] = 64;
        ov[p4 + 2] = 160;
        ov[p4 + 3] = 210;
        count++;
      } else {
        ov[p4 + 3] = 0;
      }
    }
    state.maskPixelCount = count;
    ctxMask.putImageData(state.maskOverlayData, 0, 0);
    updateUIState();
  }

  // Contiguous Color Wand Selection in perceptual CIE Lab space
  function colorWandSelect(startX, startY) {
    const w = state.width;
    const h = state.height;
    if (startX < 0 || startX >= w || startY < 0 || startY >= h) return;

    const picked = sampleColorAt(startX, startY);
    if (!picked) return;
    addPickedColor(picked);

    const data = state.imageData;
    const mask = state.mask;
    const visited = new Uint8Array(w * h);
    const queue = new Int32Array(w * h);
    let head = 0;
    let tail = 0;

    const tolSq = state.tolerance * state.tolerance;
    const ignoreLuma = state.ignoreLuma;
    const targetL = picked.lab[0];
    const targetA = picked.lab[1];
    const targetB = picked.lab[2];
    const tmpLab = [0, 0, 0];

    const startIdx = startY * w + startX;
    visited[startIdx] = 1;
    queue[tail++] = startIdx;
    let added = 0;

    while (head < tail) {
      const idx = queue[head++];
      if (!mask[idx]) {
        mask[idx] = 1;
        added++;
      }
      const x = idx % w;
      const y = (idx - x) / w;

      // 4-connected flood fill
      const neighbors = [
        x > 0 ? idx - 1 : -1,
        x < w - 1 ? idx + 1 : -1,
        y > 0 ? idx - w : -1,
        y < h - 1 ? idx + w : -1
      ];

      for (let k = 0; k < 4; k++) {
        const nIdx = neighbors[k];
        if (nIdx < 0 || visited[nIdx]) continue;
        visited[nIdx] = 1;
        const p4 = nIdx << 2;
        rgbToLab(data[p4], data[p4 + 1], data[p4 + 2], tmpLab);
        if (labDistSq(tmpLab[0], tmpLab[1], tmpLab[2], targetL, targetA, targetB, ignoreLuma) <= tolSq) {
          queue[tail++] = nIdx;
        }
      }
    }

    renderMaskOverlay();
    pushHistory();

    if (state.autoBlend && state.maskPixelCount > 0) {
      runBlend();
    } else if (added > 0) {
      showToast(`Selected ${added.toLocaleString()} matching pixels (${picked.hex})`);
    }
  }

  // Paint onto mask (freehand brush, eraser, or color-aware brush)
  function paintMaskSegment(x0, y0, x1, y1, mode) {
    const w = state.width;
    const h = state.height;
    const mask = state.mask;
    const data = state.imageData;
    const r = Math.max(1, Math.round(state.brushSize * 0.5));
    const r2 = r * r;

    const dx = x1 - x0;
    const dy = y1 - y0;
    const steps = Math.max(1, Math.ceil(Math.hypot(dx, dy) / Math.max(1, r * 0.35)));
    const tolSq = state.tolerance * state.tolerance;
    const ignoreLuma = state.ignoreLuma;
    const colors = state.pickedColors;
    const tmpLab = [0, 0, 0];

    for (let s = 0; s <= steps; s++) {
      const cx = Math.round(x0 + (dx * s) / steps);
      const cy = Math.round(y0 + (dy * s) / steps);
      const minX = Math.max(0, cx - r);
      const maxX = Math.min(w - 1, cx + r);
      const minY = Math.max(0, cy - r);
      const maxY = Math.min(h - 1, cy + r);

      for (let y = minY; y <= maxY; y++) {
        const oy = y - cy;
        const row = y * w;
        for (let x = minX; x <= maxX; x++) {
          const ox = x - cx;
          if (ox * ox + oy * oy > r2) continue;
          const idx = row + x;

          if (mode === 'eraser') {
            mask[idx] = 0;
          } else if (mode === 'brush') {
            mask[idx] = 1;
          } else if (mode === 'color-brush') {
            if (mask[idx]) continue;
            const p4 = idx << 2;
            rgbToLab(data[p4], data[p4 + 1], data[p4 + 2], tmpLab);
            for (let c = 0; c < colors.length; c++) {
              const col = colors[c].lab;
              if (labDistSq(tmpLab[0], tmpLab[1], tmpLab[2], col[0], col[1], col[2], ignoreLuma) <= tolSq) {
                mask[idx] = 1;
                break;
              }
            }
          }
        }
      }
    }
    renderMaskOverlay();
  }

  // Run Web Worker Pixel Blending / Inpainting
  function runBlend() {
    if (!state.loaded || state.processing || state.maskPixelCount === 0) return;

    state.processing = true;
    el.processingOverlay.classList.remove('hidden');
    el.processingBar.style.width = '4%';
    el.processingText.textContent =
      state.mode === 'patch' ? 'Matching nearby patches…' :
      state.mode === 'average' ? 'Averaging nearby pixels…' :
      'Blending & synthesizing texture…';
    updateUIState();

    const wkr = ensureWorker();
    const jobId = ++jobCounter;
    const t0 = performance.now();

    wkr.onmessage = (e) => {
      const msg = e.data;
      if (msg.id !== jobId) return;

      if (typeof msg.progress === 'number') {
        el.processingBar.style.width = Math.round(msg.progress * 100) + '%';
        return;
      }

      state.processing = false;
      el.processingOverlay.classList.add('hidden');

      if (!msg.ok) {
        showToast('Blend error: ' + (msg.error || 'Unknown error'));
        updateUIState();
        return;
      }

      if (!msg.empty && msg.resultBuffer) {
        const result = new Uint8ClampedArray(msg.resultBuffer);
        state.imageData = result;
        const id = new ImageData(new Uint8ClampedArray(result), state.width, state.height);
        ctxImg.putImageData(id, 0, 0);

        // Clear mask after blending so user sees clean result
        state.mask.fill(0);
        renderMaskOverlay();
        pushHistory();

        const ms = Math.round(performance.now() - t0);
        showToast(`Blended seamlessly in ${(ms / 1000).toFixed(2)}s`);
      }
      updateUIState();
    };

    const imgCopy = new Uint8ClampedArray(state.imageData);
    const maskCopy = new Uint8Array(state.mask);

    wkr.postMessage(
      {
        id: jobId,
        imageData: imgCopy,
        maskData: maskCopy,
        width: state.width,
        height: state.height,
        mode: state.mode,
        expandPx: state.expandPx,
        featherPx: state.featherPx,
        textureStrength: state.textureStrength,
        excludePicked: state.excludePicked,
        pickedColors: state.pickedColors.map((c) => ({ r: c.r, g: c.g, b: c.b })),
        tolerance: state.tolerance,
        ignoreLuma: state.ignoreLuma
      },
      [imgCopy.buffer, maskCopy.buffer]
    );
  }

  // Split Before/After View
  function updateSplitClip() {
    if (!state.splitActive) {
      el.canvasImage.style.clipPath = '';
      return;
    }
    const rect = el.stageWrap.getBoundingClientRect();
    const splitViewportX = rect.width * state.splitRatio;
    el.splitLine.style.left = splitViewportX + 'px';

    // Convert viewport X to image X
    const imgSplitX = (splitViewportX - state.panX) / state.zoom;
    const pct = Math.max(0, Math.min(100, (imgSplitX / state.width) * 100));
    // Left side shows Original (canvas-original underneath), right side shows Edited (canvas-image)
    el.canvasImage.style.clipPath = `inset(0 0 0 ${pct}%)`;
  }

  // UI Sync
  function updateUIState() {
    const hasImg = state.loaded;
    const hasMask = state.maskPixelCount > 0;
    const busy = state.processing;

    el.btnUndo.disabled = !hasImg || busy || state.historyIndex <= 0;
    el.btnRedo.disabled = !hasImg || busy || state.historyIndex >= state.history.length - 1;
    el.btnCompare.disabled = !hasImg || busy;
    el.btnSplit.disabled = !hasImg || busy;
    el.btnExport.disabled = !hasImg || busy;
    el.btnBlend.disabled = !hasImg || busy || !hasMask;
    el.btnClearMask.disabled = !hasImg || busy || !hasMask;

    el.maskCount.textContent = hasMask
      ? `${state.maskPixelCount.toLocaleString()} px selected`
      : '0 px selected';
  }

  function setTool(tool) {
    state.tool = tool;
    el.toolBtns.forEach((b) => b.classList.toggle('active', b.dataset.tool === tool));
    el.toolTip.textContent = TOOL_TIPS[tool] || '';
    el.stageWrap.style.cursor = tool === 'pan' ? 'grab' : tool === 'wand' ? 'crosshair' : 'none';
    if (tool === 'pan' || tool === 'wand') {
      el.brushCursor.classList.add('hidden');
    }
  }

  // Pointer & Multi-Touch Handling on Viewport
  const activePointers = new Map();
  let isDrawing = false;
  let isPanning = false;
  let lastImgPt = null;
  let lastPanClient = null;
  let pinchStartDist = 0;
  let pinchStartZoom = 1;
  let pinchStartMid = null;
  let pinchStartPan = null;

  function getTwoPointers() {
    const vals = Array.from(activePointers.values());
    return [vals[0], vals[1]];
  }

  el.stageWrap.addEventListener('pointerdown', (e) => {
    if (!state.loaded || state.processing) return;
    if (e.target.closest('.zoom-bar') || e.target.closest('.split-handle')) return;

    el.stageWrap.setPointerCapture(e.pointerId);
    activePointers.set(e.pointerId, { x: e.clientX, y: e.clientY });

    // Two-finger pinch/pan on touch devices
    if (activePointers.size === 2) {
      isDrawing = false;
      isPanning = false;
      const [p1, p2] = getTwoPointers();
      pinchStartDist = Math.hypot(p2.x - p1.x, p2.y - p1.y);
      pinchStartZoom = state.zoom;
      pinchStartMid = { x: (p1.x + p2.x) * 0.5, y: (p1.y + p2.y) * 0.5 };
      pinchStartPan = { x: state.panX, y: state.panY };
      return;
    }

    if (activePointers.size > 2) return;

    // Middle button, Spacebar, or Pan tool
    if (e.button === 1 || state.spaceDown || state.tool === 'pan') {
      isPanning = true;
      lastPanClient = { x: e.clientX, y: e.clientY };
      el.stageWrap.style.cursor = 'grabbing';
      return;
    }

    if (e.button !== 0 && e.pointerType === 'mouse') return;

    const pt = clientToImage(e.clientX, e.clientY);
    if (pt.x < 0 || pt.x >= state.width || pt.y < 0 || pt.y >= state.height) return;

    if (state.tool === 'wand') {
      colorWandSelect(pt.x, pt.y);
      return;
    }

    if (state.tool === 'color-brush') {
      // Auto-sample color at touch point if no colors picked yet
      if (state.pickedColors.length === 0) {
        const picked = sampleColorAt(pt.x, pt.y);
        addPickedColor(picked);
      }
      isDrawing = true;
      lastImgPt = pt;
      paintMaskSegment(pt.x, pt.y, pt.x, pt.y, 'color-brush');
    } else if (state.tool === 'brush' || state.tool === 'eraser') {
      isDrawing = true;
      lastImgPt = pt;
      paintMaskSegment(pt.x, pt.y, pt.x, pt.y, state.tool);
    }
  });

  el.stageWrap.addEventListener('pointermove', (e) => {
    if (!state.loaded) return;

    // Update desktop hover cursor & color HUD
    if (e.pointerType === 'mouse') {
      const rect = el.stageWrap.getBoundingClientRect();
      const vx = e.clientX - rect.left;
      const vy = e.clientY - rect.top;

      if ((state.tool === 'brush' || state.tool === 'eraser' || state.tool === 'color-brush') && !state.spaceDown) {
        const dia = Math.max(6, state.brushSize * state.zoom);
        el.brushCursor.style.width = dia + 'px';
        el.brushCursor.style.height = dia + 'px';
        el.brushCursor.style.left = vx + 'px';
        el.brushCursor.style.top = vy + 'px';
        el.brushCursor.classList.remove('hidden');
      } else {
        el.brushCursor.classList.add('hidden');
      }

      if (state.tool === 'wand' || state.tool === 'color-brush') {
        const pt = clientToImage(e.clientX, e.clientY);
        if (pt.x >= 0 && pt.x < state.width && pt.y >= 0 && pt.y < state.height) {
          const p4 = (pt.y * state.width + pt.x) * 4;
          const hex = rgbToHex(state.imageData[p4], state.imageData[p4 + 1], state.imageData[p4 + 2]);
          el.colorHudSwatch.style.background = hex;
          el.colorHudText.textContent = hex;
          el.colorHud.classList.remove('hidden');
        } else {
          el.colorHud.classList.add('hidden');
        }
      } else {
        el.colorHud.classList.add('hidden');
      }
    }

    if (!activePointers.has(e.pointerId)) return;
    activePointers.set(e.pointerId, { x: e.clientX, y: e.clientY });

    // Pinch-to-zoom & 2-finger pan
    if (activePointers.size === 2 && pinchStartDist > 0) {
      const [p1, p2] = getTwoPointers();
      const dist = Math.hypot(p2.x - p1.x, p2.y - p1.y);
      const mid = { x: (p1.x + p2.x) * 0.5, y: (p1.y + p2.y) * 0.5 };
      const rect = el.stageWrap.getBoundingClientRect();
      const newZoom = Math.max(0.1, Math.min(12, pinchStartZoom * (dist / pinchStartDist)));
      const ratio = newZoom / pinchStartZoom;
      const startMidX = pinchStartMid.x - rect.left;
      const startMidY = pinchStartMid.y - rect.top;
      const curMidX = mid.x - rect.left;
      const curMidY = mid.y - rect.top;
      state.zoom = newZoom;
      state.panX = curMidX - (startMidX - pinchStartPan.x) * ratio;
      state.panY = curMidY - (startMidY - pinchStartPan.y) * ratio;
      applyTransform();
      return;
    }

    if (isPanning && lastPanClient) {
      state.panX += e.clientX - lastPanClient.x;
      state.panY += e.clientY - lastPanClient.y;
      lastPanClient = { x: e.clientX, y: e.clientY };
      applyTransform();
      return;
    }

    if (isDrawing && lastImgPt) {
      const pt = clientToImage(e.clientX, e.clientY);
      paintMaskSegment(lastImgPt.x, lastImgPt.y, pt.x, pt.y, state.tool);
      lastImgPt = pt;
    }
  });

  function endPointer(e) {
    activePointers.delete(e.pointerId);
    if (activePointers.size < 2) {
      pinchStartDist = 0;
    }
    if (isPanning) {
      isPanning = false;
      lastPanClient = null;
      el.stageWrap.style.cursor = state.tool === 'pan' ? 'grab' : state.tool === 'wand' ? 'crosshair' : 'none';
    }
    if (isDrawing) {
      isDrawing = false;
      lastImgPt = null;
      pushHistory();
    }
  }

  el.stageWrap.addEventListener('pointerup', endPointer);
  el.stageWrap.addEventListener('pointercancel', endPointer);
  el.stageWrap.addEventListener('pointerleave', () => {
    el.brushCursor.classList.add('hidden');
    el.colorHud.classList.add('hidden');
  });

  // Mouse wheel zoom
  el.stageWrap.addEventListener('wheel', (e) => {
    if (!state.loaded) return;
    e.preventDefault();
    const factor = e.deltaY < 0 ? 1.14 : 1 / 1.14;
    zoomAt(e.clientX, e.clientY, factor);
  }, { passive: false });

  // Split Handle Dragging
  let draggingSplit = false;
  el.splitHandle.addEventListener('pointerdown', (e) => {
    e.stopPropagation();
    draggingSplit = true;
    el.splitHandle.setPointerCapture(e.pointerId);
  });
  el.splitHandle.addEventListener('pointermove', (e) => {
    if (!draggingSplit) return;
    const rect = el.stageWrap.getBoundingClientRect();
    state.splitRatio = Math.max(0.05, Math.min(0.95, (e.clientX - rect.left) / rect.width));
    updateSplitClip();
  });
  el.splitHandle.addEventListener('pointerup', () => { draggingSplit = false; });
  el.splitHandle.addEventListener('pointercancel', () => { draggingSplit = false; });

  // Hold-to-Compare
  function setCompare(on) {
    if (!state.loaded) return;
    state.comparing = on;
    el.canvasImage.style.opacity = on ? '0' : '1';
    el.canvasMask.style.opacity = on ? '0' : '0.72';
    el.compareBadge.classList.toggle('hidden', !on);
    el.btnCompare.classList.toggle('active', on);
  }
  el.btnCompare.addEventListener('pointerdown', () => setCompare(true));
  el.btnCompare.addEventListener('pointerup', () => setCompare(false));
  el.btnCompare.addEventListener('pointerleave', () => { if (state.comparing) setCompare(false); });
  el.btnCompare.addEventListener('pointercancel', () => setCompare(false));

  // Toggle Split View
  el.btnSplit.addEventListener('click', () => {
    if (!state.loaded) return;
    state.splitActive = !state.splitActive;
    el.btnSplit.classList.toggle('active', state.splitActive);
    el.splitLine.classList.toggle('hidden', !state.splitActive);
    updateSplitClip();
  });

  // File Inputs, Drag & Drop, Clipboard Paste
  el.fileInput.addEventListener('change', (e) => {
    if (e.target.files[0]) loadFile(e.target.files[0]);
    e.target.value = '';
  });
  el.fileInputEmpty.addEventListener('change', (e) => {
    if (e.target.files[0]) loadFile(e.target.files[0]);
    e.target.value = '';
  });
  el.btnDemo.addEventListener('click', loadDemoPhoto);

  el.viewport.addEventListener('dragover', (e) => {
    e.preventDefault();
    el.viewport.classList.add('drag-over');
  });
  el.viewport.addEventListener('dragleave', () => el.viewport.classList.remove('drag-over'));
  el.viewport.addEventListener('drop', (e) => {
    e.preventDefault();
    el.viewport.classList.remove('drag-over');
    if (e.dataTransfer.files[0]) loadFile(e.dataTransfer.files[0]);
  });

  window.addEventListener('paste', (e) => {
    const items = e.clipboardData && e.clipboardData.items;
    if (!items) return;
    for (const item of items) {
      if (item.type.startsWith('image/')) {
        loadFile(item.getAsFile());
        break;
      }
    }
  });

  // Controls Wiring
  el.toolBtns.forEach((btn) => {
    btn.addEventListener('click', () => setTool(btn.dataset.tool));
  });

  el.modePills.forEach((pill) => {
    pill.addEventListener('click', () => {
      state.mode = pill.dataset.mode;
      el.modePills.forEach((p) => p.classList.toggle('active', p === pill));
    });
  });

  el.fmtBtns.forEach((btn) => {
    btn.addEventListener('click', () => {
      state.exportFormat = btn.dataset.fmt;
      el.fmtBtns.forEach((b) => b.classList.toggle('active', b === btn));
    });
  });

  el.colorSwatches.addEventListener('click', (e) => {
    const rm = e.target.closest('.swatch-remove');
    if (!rm) return;
    const idx = parseInt(rm.dataset.idx, 10);
    if (!isNaN(idx)) {
      state.pickedColors.splice(idx, 1);
      renderSwatches();
    }
  });

  el.btnClearColors.addEventListener('click', () => {
    state.pickedColors = [];
    renderSwatches();
  });

  el.rangeTolerance.addEventListener('input', () => {
    state.tolerance = parseInt(el.rangeTolerance.value, 10);
    el.valTolerance.textContent = state.tolerance;
  });

  el.rangeExpand.addEventListener('input', () => {
    state.expandPx = parseInt(el.rangeExpand.value, 10);
    el.valExpand.textContent = state.expandPx + ' px';
  });

  el.rangeBrush.addEventListener('input', () => {
    state.brushSize = parseInt(el.rangeBrush.value, 10);
    el.valBrush.textContent = state.brushSize + ' px';
  });

  el.rangeTexture.addEventListener('input', () => {
    const v = parseInt(el.rangeTexture.value, 10);
    state.textureStrength = v / 100;
    el.valTexture.textContent = v + '%';
  });

  el.rangeFeather.addEventListener('input', () => {
    state.featherPx = parseInt(el.rangeFeather.value, 10);
    el.valFeather.textContent = state.featherPx + ' px';
  });

  el.chkIgnoreLuma.addEventListener('change', () => {
    state.ignoreLuma = el.chkIgnoreLuma.checked;
  });
  el.chkAutoBlend.addEventListener('change', () => {
    state.autoBlend = el.chkAutoBlend.checked;
  });
  el.chkExcludePicked.addEventListener('change', () => {
    state.excludePicked = el.chkExcludePicked.checked;
  });

  el.btnBlend.addEventListener('click', runBlend);
  el.btnClearMask.addEventListener('click', () => {
    if (!state.loaded || state.maskPixelCount === 0) return;
    state.mask.fill(0);
    renderMaskOverlay();
    pushHistory();
  });

  el.btnUndo.addEventListener('click', () => restoreHistory(state.historyIndex - 1));
  el.btnRedo.addEventListener('click', () => restoreHistory(state.historyIndex + 1));

  el.btnZoomIn.addEventListener('click', () => {
    const r = el.stageWrap.getBoundingClientRect();
    zoomAt(r.left + r.width / 2, r.top + r.height / 2, 1.25);
  });
  el.btnZoomOut.addEventListener('click', () => {
    const r = el.stageWrap.getBoundingClientRect();
    zoomAt(r.left + r.width / 2, r.top + r.height / 2, 1 / 1.25);
  });
  el.btnZoomFit.addEventListener('click', fitToViewport);

  el.btnTogglePanel.addEventListener('click', () => {
    el.sidebar.classList.toggle('collapsed');
    setTimeout(fitToViewport, 240);
  });

  // Export Full-Resolution Image Locally
  el.btnExport.addEventListener('click', () => {
    if (!state.loaded) return;
    const isJpg = state.exportFormat === 'jpeg';
    const mime = isJpg ? 'image/jpeg' : 'image/png';
    const ext = isJpg ? 'jpg' : 'png';
    el.canvasImage.toBlob(
      (blob) => {
        if (!blob) return;
        const url = URL.createObjectURL(blob);
        const a = document.createElement('a');
        a.href = url;
        a.download = `${state.fileName}-pixelblend.${ext}`;
        document.body.appendChild(a);
        a.click();
        a.remove();
        setTimeout(() => URL.revokeObjectURL(url), 1000);
        showToast(`Saved ${a.download}`);
      },
      mime,
      isJpg ? 0.95 : undefined
    );
  });

  // Keyboard Shortcuts
  window.addEventListener('keydown', (e) => {
    if (e.target.tagName === 'INPUT') return;
    if (e.code === 'Space' && !state.spaceDown) {
      state.spaceDown = true;
      el.stageWrap.style.cursor = 'grab';
      el.brushCursor.classList.add('hidden');
    } else if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === 'z') {
      e.preventDefault();
      if (e.shiftKey) restoreHistory(state.historyIndex + 1);
      else restoreHistory(state.historyIndex - 1);
    } else if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === 'y') {
      e.preventDefault();
      restoreHistory(state.historyIndex + 1);
    } else if (e.key === 'Enter' && state.maskPixelCount > 0) {
      e.preventDefault();
      runBlend();
    } else if (e.key === 'Escape' && state.maskPixelCount > 0) {
      state.mask.fill(0);
      renderMaskOverlay();
      pushHistory();
    } else if (e.key === '[') {
      state.brushSize = Math.max(4, state.brushSize - 4);
      el.rangeBrush.value = state.brushSize;
      el.valBrush.textContent = state.brushSize + ' px';
    } else if (e.key === ']') {
      state.brushSize = Math.min(120, state.brushSize + 4);
      el.rangeBrush.value = state.brushSize;
      el.valBrush.textContent = state.brushSize + ' px';
    }
  });

  window.addEventListener('keyup', (e) => {
    if (e.code === 'Space') {
      state.spaceDown = false;
      el.stageWrap.style.cursor = state.tool === 'pan' ? 'grab' : state.tool === 'wand' ? 'crosshair' : 'none';
    }
  });

  window.addEventListener('resize', () => {
    if (state.loaded && state.splitActive) updateSplitClip();
  });

  // Init
  setTool('wand');
  updateUIState();
  console.log(`PixelBlend v${APP_VERSION} initialized (100% local)`);
})();
