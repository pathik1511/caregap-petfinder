// First-photo features, computed in the visitor's browser. The photo never leaves the device.
// 1) MobileNetV2 (ImageNet weights, ONNX, run by ONNX Runtime Web on WebAssembly) -> 1280-d embedding -> PCA 16 (from model.json).
// 2) A 64-bit difference hash (dHash) for the duplicate-photo check.
// Idea credit: first-image CNN features and duplicate-image detection were used by the 2019 PetFinder.my Adoption Prediction
// 2nd-place team; pretrained ImageNet features by the 2021 Pawpularity 1st-place solution. No code was copied.
(function (root) {
  let loading = null;
  function ensure(model) {
    if (!loading) loading = (async () => {
      if (!root.ort) await new Promise((res, rej) => { const s = document.createElement('script'); s.src = 'vendor/ort.wasm.min.js'; s.onload = res; s.onerror = rej; document.head.appendChild(s); });
      root.ort.env.wasm.wasmPaths = new URL('vendor/', location.href).href; root.ort.env.wasm.numThreads = 1;
      return root.ort.InferenceSession.create(model.photo.model, { executionProviders: ['wasm'] });
    })();
    return loading;
  }
  function pixels(img, w, h) {
    const c = document.createElement('canvas'); c.width = w; c.height = h; const g = c.getContext('2d');
    g.imageSmoothingEnabled = true; g.imageSmoothingQuality = 'low'; g.drawImage(img, 0, 0, w, h); return g.getImageData(0, 0, w, h).data;
  }
  // Bilinear resize to 224x224 with half-pixel centres, written out so it matches tf.image.resize (used in training) exactly,
  // instead of relying on the browser's own canvas scaling. Output is scaled to [-1, 1], NHWC.
  function resize224(img) {
    const W = img.naturalWidth || img.width, H = img.naturalHeight || img.height, d = pixels(img, W, H), O = 224, x = new Float32Array(O * O * 3);
    const sy = H / O, sx = W / O;
    for (let oy = 0; oy < O; oy++) {
      const iy = (oy + 0.5) * sy - 0.5, fy = Math.floor(iy), y0 = Math.max(fy, 0), y1 = Math.min(fy + 1, H - 1), wy = iy - fy;
      for (let ox = 0; ox < O; ox++) {
        const ix = (ox + 0.5) * sx - 0.5, fx = Math.floor(ix), x0 = Math.max(fx, 0), x1 = Math.min(fx + 1, W - 1), wx = ix - fx;
        for (let c = 0; c < 3; c++) {
          const a = d[(y0 * W + x0) * 4 + c], b = d[(y0 * W + x1) * 4 + c], e = d[(y1 * W + x0) * 4 + c], f = d[(y1 * W + x1) * 4 + c];
          const top = a + (b - a) * wx, bot = e + (f - e) * wx; x[(oy * O + ox) * 3 + c] = (top + (bot - top) * wy) / 127.5 - 1;
        }
      }
    }
    return x;
  }
  async function embed(model, img) {
    const s = await ensure(model), x = resize224(img);
    const out = await s.run({ [s.inputNames[0]]: new root.ort.Tensor('float32', x, [1, 224, 224, 3]) }), e = out[s.outputNames[0]].data, P = model.photo;
    return P.pca_components.map(c => { let v = 0; for (let k = 0; k < c.length; k++) v += (e[k] - P.pca_mean[k]) * c[k]; return v; });
  }
  function dhash(img) {
    const d = pixels(img, 9, 8), g = []; for (let i = 0; i < d.length; i += 4) g.push(0.299 * d[i] + 0.587 * d[i + 1] + 0.114 * d[i + 2]);
    let b = ''; for (let r = 0; r < 8; r++) for (let c = 0; c < 8; c++) b += g[r * 9 + c + 1] > g[r * 9 + c] ? '1' : '0'; return b;
  }
  const hamming = (a, b) => { let n = 0; for (let i = 0; i < 64; i++) if (a[i] !== b[i]) n++; return n; };
  async function loadImage(src) { const im = new Image(); im.src = src; await im.decode(); return im; }
  root.Photo = { embed, dhash, hamming, loadImage, ensure };
})(this);
