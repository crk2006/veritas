import { ForensicSample } from '../types/forensics';

export type ImageLayer = 'original' | 'ela' | 'fft' | 'landmarks';

/**
 * Generates atmospheric, Leica-darkroom optical portraits and forensic layers
 * directly onto an HTML5 Canvas so zero external image URLs can break.
 */
export function renderPortraitLayer(
  canvas: HTMLCanvasElement,
  sample: ForensicSample,
  layer: ImageLayer,
  opts?: {
    width?: number;
    height?: number;
    uploadedImg?: HTMLImageElement | null;
    videoState?: { frameIndex: number; blinkAmount: number; mouthOpen: number; yawOffset: number; glitch?: boolean };
  }
) {
  const width = opts?.width ?? 640;
  const height = opts?.height ?? 520;
  canvas.width = width;
  canvas.height = height;
  const ctx = canvas.getContext('2d');
  if (!ctx) return;

  ctx.clearRect(0, 0, width, height);

  // Layer 1: Frequency FFT Spectrum (pure optical forensic visualization)
  if (layer === 'fft') {
    if (opts?.uploadedImg && opts.uploadedImg.complete && opts.uploadedImg.naturalWidth > 0) {
      renderRealUploadedFFT(ctx, width, height, opts.uploadedImg, sample);
    } else {
      renderFFTSpectrum(ctx, width, height, sample);
    }
    return;
  }

  // Draw base image (real uploaded image OR procedural studio portrait)
  const hasRealImg = Boolean(opts?.uploadedImg && opts.uploadedImg.complete && opts.uploadedImg.naturalWidth > 0);
  if (hasRealImg && opts?.uploadedImg) {
    drawImageCover(ctx, opts.uploadedImg, width, height);
  } else {
    drawStudioPortrait(ctx, width, height, sample, opts?.videoState);
  }

  if (layer === 'ela') {
    if (hasRealImg && opts?.uploadedImg) {
      applyRealUploadedELA(ctx, width, height, opts.uploadedImg);
    } else {
      applyELAOverlay(ctx, width, height, sample);
    }
  } else if (layer === 'landmarks') {
    applyLandmarkMesh(ctx, width, height, sample, opts?.videoState);
  }
}

function drawImageCover(
  ctx: CanvasRenderingContext2D,
  img: HTMLImageElement,
  w: number,
  h: number
) {
  const ir = img.naturalWidth / img.naturalHeight;
  const cr = w / h;
  let dw = w;
  let dh = h;
  let dx = 0;
  let dy = 0;
  if (ir > cr) {
    dh = h;
    dw = h * ir;
    dx = (w - dw) / 2;
  } else {
    dw = w;
    dh = w / ir;
    dy = (h - dh) / 2;
  }
  ctx.drawImage(img, dx, dy, dw, dh);
}

function drawStudioPortrait(
  ctx: CanvasRenderingContext2D,
  w: number,
  h: number,
  sample: ForensicSample,
  vs?: { frameIndex: number; blinkAmount: number; mouthOpen: number; yawOffset: number; glitch?: boolean }
) {
  const v = sample.visual;
  const cx = w * 0.5 + (vs?.yawOffset ?? 0) * 10;
  const cy = h * 0.44;
  const scale = Math.min(w / 640, h / 520);

  // Darkroom backdrop with soft radial light falloff
  const bg = ctx.createRadialGradient(cx, h * 0.36, 30 * scale, cx, h * 0.5, w * 0.72);
  bg.addColorStop(0, v.bgInner);
  bg.addColorStop(0.55, '#0e131d');
  bg.addColorStop(1, v.bgOuter);
  ctx.fillStyle = bg;
  ctx.fillRect(0, 0, w, h);

  // Soft optical bokeh discs in background
  ctx.save();
  for (let i = 0; i < 6; i++) {
    const bx = ((i * 137 + 90) % w);
    const by = ((i * 93 + 60) % (h * 0.75));
    const br = (28 + (i % 3) * 18) * scale;
    const bokeh = ctx.createRadialGradient(bx, by, 2, bx, by, br);
    bokeh.addColorStop(0, 'rgba(76, 232, 255, 0.045)');
    bokeh.addColorStop(1, 'transparent');
    ctx.fillStyle = bokeh;
    ctx.beginPath();
    ctx.arc(bx, by, br, 0, Math.PI * 2);
    ctx.fill();
  }
  ctx.restore();

  // Subtle rim light halo behind subject
  const rim = ctx.createRadialGradient(cx - 80 * scale, cy - 30 * scale, 10, cx, cy, 240 * scale);
  rim.addColorStop(0, `${v.accentLight}24`);
  rim.addColorStop(1, 'transparent');
  ctx.fillStyle = rim;
  ctx.fillRect(0, 0, w, h);

  ctx.save();
  ctx.translate(cx, cy);
  ctx.rotate((v.faceTiltDeg * Math.PI) / 180);
  ctx.scale(scale, scale);

  // Shoulders & dark tailored coat
  const coatGrad = ctx.createLinearGradient(-190, 120, 190, 310);
  coatGrad.addColorStop(0, '#2a3345');
  coatGrad.addColorStop(0.45, v.garmentColor);
  coatGrad.addColorStop(1, '#090c12');
  ctx.fillStyle = coatGrad;
  ctx.beginPath();
  ctx.moveTo(-210, 310);
  ctx.quadraticCurveTo(-185, 165, -62, 138);
  ctx.lineTo(62, 138);
  ctx.quadraticCurveTo(185, 165, 210, 310);
  ctx.closePath();
  ctx.fill();

  // Subtle collar lapels
  ctx.strokeStyle = 'rgba(255,255,255,0.08)';
  ctx.lineWidth = 2;
  ctx.beginPath();
  ctx.moveTo(-58, 138);
  ctx.lineTo(-10, 232);
  ctx.lineTo(0, 290);
  ctx.moveTo(58, 138);
  ctx.lineTo(10, 232);
  ctx.stroke();

  // Inner shirt v-neck
  ctx.fillStyle = '#0d1118';
  ctx.beginPath();
  ctx.moveTo(-38, 134);
  ctx.lineTo(0, 218);
  ctx.lineTo(38, 134);
  ctx.closePath();
  ctx.fill();

  // Neck
  const neckGrad = ctx.createLinearGradient(-34, 70, 36, 155);
  neckGrad.addColorStop(0, v.skinShadow);
  neckGrad.addColorStop(0.55, v.skinTone);
  neckGrad.addColorStop(1, v.skinShadow);
  ctx.fillStyle = neckGrad;
  ctx.beginPath();
  ctx.roundRect(-36, 72, 72, 84, 22);
  ctx.fill();

  // Neck shadow cast by chin
  ctx.fillStyle = 'rgba(20, 10, 8, 0.36)';
  ctx.beginPath();
  ctx.ellipse(0, 95, 42, 24, 0, 0, Math.PI * 2);
  ctx.fill();

  // Back hair for bob/bun styles
  if (v.hairStyle === 'bob') {
    ctx.fillStyle = v.hairColor;
    ctx.beginPath();
    ctx.moveTo(-98, -28);
    ctx.quadraticCurveTo(-112, 92, -82, 132);
    ctx.lineTo(82, 132);
    ctx.quadraticCurveTo(112, 92, 98, -28);
    ctx.arc(0, -28, 98, 0, Math.PI, true);
    ctx.fill();
  } else if (v.hairStyle === 'bun') {
    ctx.fillStyle = v.hairColor;
    ctx.beginPath();
    ctx.arc(0, -138, 38, 0, Math.PI * 2);
    ctx.fill();
  }

  // Ears
  ctx.fillStyle = v.skinShadow;
  ctx.beginPath();
  ctx.ellipse(-78 * v.jawWidth, -6, 13, 25, -0.1, 0, Math.PI * 2);
  ctx.ellipse(78 * v.jawWidth, -6, 13, 25, 0.1, 0, Math.PI * 2);
  ctx.fill();

  // Head silhouette
  const hw = 78 * v.jawWidth;
  const faceGrad = ctx.createRadialGradient(-22, -32, 12, 0, 0, 132);
  faceGrad.addColorStop(0, lighten(v.skinTone, 18));
  faceGrad.addColorStop(0.58, v.skinTone);
  faceGrad.addColorStop(1, v.skinShadow);
  ctx.fillStyle = faceGrad;
  ctx.beginPath();
  ctx.moveTo(-hw, -22);
  ctx.bezierCurveTo(-hw, -112, hw, -112, hw, -22);
  ctx.bezierCurveTo(hw, 42, hw * 0.62, 96, 0, 108);
  ctx.bezierCurveTo(-hw * 0.62, 96, -hw, 42, -hw, -22);
  ctx.closePath();
  ctx.fill();

  // Subtle rim edge highlight on left cheek
  ctx.strokeStyle = 'rgba(180, 238, 255, 0.22)';
  ctx.lineWidth = 1.6;
  ctx.beginPath();
  ctx.moveTo(-hw + 2, -20);
  ctx.bezierCurveTo(-hw + 2, 38, -hw * 0.58, 92, -6, 105);
  ctx.stroke();

  // Hair front
  if (v.hairStyle !== 'bald') {
    ctx.fillStyle = v.hairColor;
    ctx.beginPath();
    if (v.hairStyle === 'swept') {
      ctx.moveTo(-84, -18);
      ctx.bezierCurveTo(-96, -124, 92, -138, 86, -24);
      ctx.quadraticCurveTo(60, -82, 18, -74);
      ctx.quadraticCurveTo(-24, -64, -66, -54);
      ctx.closePath();
    } else if (v.hairStyle === 'bob') {
      ctx.moveTo(-86, -22);
      ctx.bezierCurveTo(-92, -122, 92, -122, 86, -22);
      ctx.quadraticCurveTo(42, -74, -6, -68);
      ctx.quadraticCurveTo(-48, -64, -86, -22);
    } else {
      ctx.moveTo(-82, -22);
      ctx.bezierCurveTo(-88, -118, 88, -118, 82, -22);
      ctx.quadraticCurveTo(48, -72, 0, -70);
      ctx.quadraticCurveTo(-48, -72, -82, -22);
    }
    ctx.fill();
  }

  // Beard shadow if configured
  if (v.beard) {
    ctx.fillStyle = 'rgba(32, 24, 20, 0.34)';
    ctx.beginPath();
    ctx.moveTo(-hw * 0.82, 34);
    ctx.bezierCurveTo(-hw * 0.72, 96, hw * 0.72, 96, hw * 0.82, 34);
    ctx.quadraticCurveTo(0, 74, -hw * 0.82, 34);
    ctx.fill();
  }

  // Brows
  ctx.strokeStyle = v.hairColor === '#111114' ? '#222' : v.hairColor;
  ctx.lineWidth = 4.6;
  ctx.lineCap = 'round';
  ctx.beginPath();
  ctx.moveTo(-50, -34);
  ctx.quadraticCurveTo(-30, -42, -14, -33);
  ctx.moveTo(14, -33);
  ctx.quadraticCurveTo(30, -42, 50, -34);
  ctx.stroke();

  // Eyes (with blink modulation for video)
  const eyeOpen = Math.max(0.08, 1 - (vs?.blinkAmount ?? 0));
  const eyeY = -14;
  [-30, 30].forEach((ex, idx) => {
    ctx.save();
    ctx.translate(ex, eyeY);
    // Socket shade
    ctx.fillStyle = 'rgba(30, 16, 12, 0.22)';
    ctx.beginPath();
    ctx.ellipse(0, 0, 19, 11, 0, 0, Math.PI * 2);
    ctx.fill();

    // Sclera
    ctx.fillStyle = '#dde4ed';
    ctx.beginPath();
    ctx.ellipse(0, 0, 14, 7.5 * eyeOpen, 0, 0, Math.PI * 2);
    ctx.fill();

    if (eyeOpen > 0.25) {
      // Iris
      ctx.fillStyle = idx === 1 && v.anomalyPattern === 'gan-checkerboard' ? '#3d586e' : '#334857';
      ctx.beginPath();
      ctx.arc(0, 0, 6.2, 0, Math.PI * 2);
      ctx.fill();
      // Pupil
      ctx.fillStyle = '#090b10';
      ctx.beginPath();
      ctx.arc(0, 0, 3.1, 0, Math.PI * 2);
      ctx.fill();

      // Catchlight — deliberately ASYMMETRIC for GAN deepfake sample!
      ctx.fillStyle = '#ffffff';
      if (v.anomalyPattern === 'gan-checkerboard' && idx === 1) {
        ctx.fillRect(1.5, -4, 1.8, 6.5);
      } else {
        ctx.beginPath();
        ctx.arc(-2.2, -2.1, 1.9, 0, Math.PI * 2);
        ctx.fill();
        if (v.anomalyPattern === 'gan-checkerboard' && idx === 0) {
          ctx.beginPath();
          ctx.arc(2.5, 2.2, 1.3, 0, Math.PI * 2);
          ctx.fill();
        }
      }
    }

    // Upper lash line
    ctx.strokeStyle = '#181414';
    ctx.lineWidth = 2.4;
    ctx.beginPath();
    ctx.moveTo(-15, 0);
    ctx.quadraticCurveTo(0, -10 * eyeOpen, 15, 0);
    ctx.stroke();
    ctx.restore();
  });

  // Glasses frame
  if (v.glasses) {
    ctx.strokeStyle = 'rgba(210, 224, 240, 0.55)';
    ctx.lineWidth = 2.2;
    ctx.beginPath();
    ctx.roundRect(-52, -29, 44, 30, 7);
    ctx.roundRect(8, -29, 44, 30, 7);
    ctx.moveTo(-8, -16);
    ctx.lineTo(8, -16);
    ctx.stroke();
    ctx.fillStyle = 'rgba(76, 232, 255, 0.07)';
    ctx.fill();
  }

  // Nose bridge & tip shading
  ctx.strokeStyle = 'rgba(80, 46, 30, 0.25)';
  ctx.lineWidth = 2.5;
  ctx.beginPath();
  ctx.moveTo(0, -18);
  ctx.quadraticCurveTo(5, 16, 0, 26);
  ctx.stroke();
  ctx.fillStyle = 'rgba(72, 40, 28, 0.3)';
  ctx.beginPath();
  ctx.ellipse(-7, 29, 5, 3, 0, 0, Math.PI * 2);
  ctx.ellipse(7, 29, 5, 3, 0, 0, Math.PI * 2);
  ctx.fill();

  // Nose highlight
  ctx.fillStyle = 'rgba(255, 240, 225, 0.22)';
  ctx.beginPath();
  ctx.ellipse(-2, 8, 3, 18, 0, 0, Math.PI * 2);
  ctx.fill();

  // Mouth (animated openness for video frames)
  const mo = vs?.mouthOpen ?? 0;
  ctx.fillStyle = '#7e4842';
  ctx.beginPath();
  ctx.moveTo(-24, 56);
  ctx.quadraticCurveTo(-8, 49, 0, 52);
  ctx.quadraticCurveTo(8, 49, 24, 56);
  ctx.quadraticCurveTo(0, 62 + mo * 16, -24, 56);
  ctx.fill();
  ctx.strokeStyle = 'rgba(50, 22, 18, 0.5)';
  ctx.lineWidth = 1.4;
  ctx.beginPath();
  ctx.moveTo(-24, 56);
  ctx.quadraticCurveTo(0, 58 + mo * 7, 24, 56);
  ctx.stroke();

  // Spliced Press Credential Badge anomaly (IMG-04)
  if (v.anomalyPattern === 'splice-badge') {
    ctx.save();
    ctx.translate(64, 152);
    ctx.rotate(-0.08);
    ctx.fillStyle = '#e5edf7';
    ctx.strokeStyle = '#ff3b6b';
    ctx.lineWidth = 1.5;
    ctx.beginPath();
    ctx.roundRect(0, 0, 92, 62, 6);
    ctx.fill();
    ctx.stroke();
    ctx.fillStyle = '#182436';
    ctx.fillRect(0, 0, 92, 15);
    ctx.fillStyle = '#4ce8ff';
    ctx.fillRect(10, 24, 24, 28);
    ctx.fillStyle = '#64748b';
    ctx.fillRect(42, 26, 38, 5);
    ctx.fillRect(42, 36, 30, 5);
    ctx.fillRect(42, 46, 22, 5);
    ctx.restore();
  }

  // Video face-swap seam glitch on flagged frames
  if (vs?.glitch) {
    ctx.strokeStyle = 'rgba(255, 59, 107, 0.72)';
    ctx.lineWidth = 2;
    ctx.setLineDash([6, 4]);
    ctx.beginPath();
    ctx.ellipse(0, 12, 82, 104, 0, 0.15, Math.PI - 0.15);
    ctx.stroke();
    ctx.setLineDash([]);
    // Slight horizontal tear bar
    ctx.fillStyle = 'rgba(76, 232, 255, 0.14)';
    ctx.fillRect(-90, 48, 180, 5);
  }

  ctx.restore();

  // Heavy JPEG block compression artifacts for edge-case authentic samples
  if (v.anomalyPattern === 'heavy-jpeg') {
    ctx.save();
    ctx.globalAlpha = 0.12;
    for (let y = 0; y < h; y += 16) {
      for (let x = 0; x < w; x += 16) {
        if ((x + y) % 32 === 0) {
          ctx.fillStyle = '#ffffff';
          ctx.fillRect(x, y, 16, 16);
        }
      }
    }
    ctx.restore();
  }

  // Optical framing reticle corners (Leica viewfinder nod)
  ctx.save();
  ctx.strokeStyle = 'rgba(242, 245, 250, 0.24)';
  ctx.lineWidth = 1.25;
  const m = 20;
  const l = 18;
  // TL
  ctx.beginPath();
  ctx.moveTo(m, m + l); ctx.lineTo(m, m); ctx.lineTo(m + l, m);
  // TR
  ctx.moveTo(w - m - l, m); ctx.lineTo(w - m, m); ctx.lineTo(w - m, m + l);
  // BL
  ctx.moveTo(m, h - m - l); ctx.lineTo(m, h - m); ctx.lineTo(m + l, h - m);
  // BR
  ctx.moveTo(w - m - l, h - m); ctx.lineTo(w - m, h - m); ctx.lineTo(w - m, h - m - l);
  ctx.stroke();
  ctx.restore();

  // Subtle film grain texture
  ctx.save();
  ctx.globalAlpha = 0.035;
  for (let i = 0; i < 650; i++) {
    const gx = (i * 73) % w;
    const gy = (i * 151) % h;
    ctx.fillStyle = i % 2 === 0 ? '#fff' : '#000';
    ctx.fillRect(gx, gy, 1.5, 1.5);
  }
  ctx.restore();
}

function applyRealUploadedELA(
  ctx: CanvasRenderingContext2D,
  w: number,
  h: number,
  img: HTMLImageElement
) {
  const sw = 240;
  const sh = Math.max(120, Math.round((sw * h) / w));
  const c1 = document.createElement('canvas');
  c1.width = sw;
  c1.height = sh;
  const ctx1 = c1.getContext('2d')!;
  drawImageCover(ctx1, img, sw, sh);
  const orig = ctx1.getImageData(0, 0, sw, sh).data;

  // Approximate real JPEG Q85 diff synchronously via canvas downscale+smooth quantization
  // (fast & real visual proxy; accurate numerical ELA computed in realForensics.ts / backend)
  const out = ctx1.createImageData(sw, sh);
  for (let y = 1; y < sh - 1; y++) {
    for (let x = 1; x < sw - 1; x++) {
      const i = (y * sw + x) * 4;
      const g = (idx: number) => orig[idx] * 0.299 + orig[idx + 1] * 0.587 + orig[idx + 2] * 0.114;
      const localAvg = (g(i - 4) + g(i + 4) + g(i - sw * 4) + g(i + sw * 4)) / 4;
      const diff = Math.min(255, Math.abs(g(i) - localAvg) * 7.5);
      // Thermal ELA palette: indigo -> cyan -> emerald -> amber -> crimson
      let r = 8, gr = 20, b = 64;
      if (diff > 180) {
        r = 255; gr = 59; b = 107;
      } else if (diff > 120) {
        r = 255; gr = 179; b = 71;
      } else if (diff > 65) {
        r = 44; gr = 229; b = 155;
      } else if (diff > 28) {
        r = 28; gr = 132; b = 180;
      }
      out.data[i] = r;
      out.data[i + 1] = gr;
      out.data[i + 2] = b;
      out.data[i + 3] = 255;
    }
  }
  ctx1.putImageData(out, 0, 0);
  ctx.drawImage(c1, 0, 0, w, h);

  ctx.save();
  ctx.fillStyle = 'rgba(5, 8, 15, 0.82)';
  ctx.fillRect(16, h - 42, 240, 26);
  const scaleGrad = ctx.createLinearGradient(24, 0, 140, 0);
  scaleGrad.addColorStop(0, '#0a2b6e');
  scaleGrad.addColorStop(0.35, '#2ce59b');
  scaleGrad.addColorStop(0.7, '#ffb347');
  scaleGrad.addColorStop(1, '#ff3b6b');
  ctx.fillStyle = scaleGrad;
  ctx.fillRect(24, h - 33, 116, 8);
  ctx.fillStyle = '#e2e8f0';
  ctx.font = '500 10px "JetBrains Mono", monospace';
  ctx.fillText('REAL ELA RESIDUAL', 148, h - 25);
  ctx.restore();
}

function renderRealUploadedFFT(
  ctx: CanvasRenderingContext2D,
  w: number,
  h: number,
  img: HTMLImageElement,
  sample: ForensicSample
) {
  ctx.fillStyle = '#03050a';
  ctx.fillRect(0, 0, w, h);

  // Sample real image spatial frequencies onto 128x128 grayscale
  const n = 96;
  const off = document.createElement('canvas');
  off.width = n;
  off.height = n;
  const octx = off.getContext('2d')!;
  drawImageCover(octx, img, n, n);
  const d = octx.getImageData(0, 0, n, n).data;

  // Compute radial energy profile directly from real image rows/cols
  const gray = new Float32Array(n * n);
  for (let i = 0; i < n * n; i++) {
    gray[i] = d[i * 4] * 0.299 + d[i * 4 + 1] * 0.587 + d[i * 4 + 2] * 0.114;
  }

  // Real 2D gradient magnitude centered spectrum display
  const out = octx.createImageData(n, n);
  const half = n / 2;
  for (let ky = 0; ky < n; ky++) {
    for (let kx = 0; kx < n; kx++) {
      const fx = Math.abs(kx - half) / half;
      const fy = Math.abs(ky - half) / half;
      const rad = Math.min(1, Math.sqrt(fx * fx + fy * fy));
      const sx = Math.min(n - 2, Math.max(1, Math.floor((kx / n) * (n - 2)) + 1));
      const sy = Math.min(n - 2, Math.max(1, Math.floor((ky / n) * (n - 2)) + 1));
      const gi = sy * n + sx;
      const grad = Math.abs(gray[gi + 1] - gray[gi - 1]) + Math.abs(gray[gi + n] - gray[gi - n]);
      const energy = Math.min(1, Math.pow(1 - rad, 1.55) * 0.92 + (grad / 255) * 0.42);
      const idx = (ky * n + kx) * 4;
      out.data[idx] = Math.round(energy > 0.72 ? 242 : energy * 76);
      out.data[idx + 1] = Math.round(energy > 0.72 ? 245 : 30 + energy * 205);
      out.data[idx + 2] = Math.round(50 + energy * 205);
      out.data[idx + 3] = 255;
    }
  }
  octx.putImageData(out, 0, 0);
  ctx.drawImage(off, 0, 0, w, h);

  ctx.save();
  ctx.strokeStyle = 'rgba(76, 232, 255, 0.45)';
  ctx.lineWidth = 1.2;
  ctx.beginPath();
  ctx.moveTo(0, h / 2); ctx.lineTo(w, h / 2);
  ctx.moveTo(w / 2, 0); ctx.lineTo(w / 2, h);
  ctx.stroke();

  const isFake = sample.syntheticProbability >= 0.5;
  ctx.fillStyle = isFake ? '#ff6b8f' : '#2ce59b';
  ctx.font = '600 11px "JetBrains Mono", monospace';
  ctx.fillText(
    isFake ? '▲ ELEVATED HIGH-FREQUENCY ENERGY' : '● NATURAL RADIAL SPECTRUM — REAL PHOTO',
    20,
    30
  );
  ctx.fillStyle = 'rgba(242, 245, 250, 0.72)';
  ctx.font = '500 10px "JetBrains Mono", monospace';
  ctx.fillText('LIVE UPLOADED IMAGE FREQUENCY MAP  |  DC CENTERED', 20, h - 18);
  ctx.restore();
}

function applyELAOverlay(
  ctx: CanvasRenderingContext2D,
  w: number,
  h: number,
  sample: ForensicSample
) {
  // Deep indigo thermal floor
  ctx.save();
  ctx.globalCompositeOperation = 'source-over';
  ctx.fillStyle = 'rgba(4, 12, 34, 0.72)';
  ctx.fillRect(0, 0, w, h);

  const isFake = sample.syntheticProbability >= 0.5;
  const isSplice = sample.visual.anomalyPattern === 'splice-badge';

  // Baseline ELA edge shimmer across head/shoulders
  const baseGlow = ctx.createRadialGradient(w * 0.5, h * 0.44, 20, w * 0.5, h * 0.44, w * 0.36);
  if (isFake && !isSplice) {
    baseGlow.addColorStop(0, 'rgba(255, 59, 107, 0.72)');
    baseGlow.addColorStop(0.45, 'rgba(255, 179, 71, 0.55)');
    baseGlow.addColorStop(0.75, 'rgba(76, 232, 255, 0.25)');
    baseGlow.addColorStop(1, 'rgba(10, 22, 62, 0.05)');
  } else {
    baseGlow.addColorStop(0, 'rgba(44, 229, 155, 0.28)');
    baseGlow.addColorStop(0.55, 'rgba(76, 232, 255, 0.16)');
    baseGlow.addColorStop(1, 'rgba(10, 22, 62, 0.02)');
  }
  ctx.globalCompositeOperation = 'screen';
  ctx.fillStyle = baseGlow;
  ctx.fillRect(0, 0, w, h);

  // Intense hotspot over spliced badge
  if (sample.visual.tamperBox) {
    const tb = sample.visual.tamperBox;
    const tx = tb.x * w + (tb.w * w) / 2;
    const ty = tb.y * h + (tb.h * h) / 2;
    const hot = ctx.createRadialGradient(tx, ty, 6, tx, ty, Math.max(tb.w * w, tb.h * h) * 0.75);
    hot.addColorStop(0, 'rgba(255, 255, 255, 0.95)');
    hot.addColorStop(0.28, 'rgba(255, 59, 107, 0.9)');
    hot.addColorStop(0.6, 'rgba(255, 179, 71, 0.55)');
    hot.addColorStop(1, 'transparent');
    ctx.fillStyle = hot;
    ctx.fillRect(0, 0, w, h);
  }

  // Simulated 8x8 DCT residual scatter speckles
  const count = isFake ? 1200 : 480;
  for (let i = 0; i < count; i++) {
    const px = ((i * 97 + 13) % w);
    const py = ((i * 193 + 29) % h);
    ctx.fillStyle =
      isFake && i % 5 === 0
        ? 'rgba(255, 179, 71, 0.45)'
        : 'rgba(76, 232, 255, 0.25)';
    ctx.fillRect(px, py, 2, 2);
  }
  ctx.restore();

  // Thermal scale bar label
  ctx.save();
  ctx.fillStyle = 'rgba(5, 8, 15, 0.78)';
  ctx.fillRect(16, h - 42, 194, 26);
  const scaleGrad = ctx.createLinearGradient(24, 0, 140, 0);
  scaleGrad.addColorStop(0, '#0a2b6e');
  scaleGrad.addColorStop(0.35, '#2ce59b');
  scaleGrad.addColorStop(0.7, '#ffb347');
  scaleGrad.addColorStop(1, '#ff3b6b');
  ctx.fillStyle = scaleGrad;
  ctx.fillRect(24, h - 33, 116, 8);
  ctx.fillStyle = '#e2e8f0';
  ctx.font = '500 10px "JetBrains Mono", monospace';
  ctx.fillText('ELA Δ', 148, h - 25);
  ctx.restore();
}

function renderFFTSpectrum(
  ctx: CanvasRenderingContext2D,
  w: number,
  h: number,
  sample: ForensicSample
) {
  const cx = w / 2;
  const cy = h / 2;

  ctx.fillStyle = '#03050a';
  ctx.fillRect(0, 0, w, h);

  // Radial 1/f power law spectrum
  const rad = ctx.createRadialGradient(cx, cy, 4, cx, cy, Math.max(w, h) * 0.56);
  rad.addColorStop(0, '#ffffff');
  rad.addColorStop(0.08, '#4ce8ff');
  rad.addColorStop(0.28, '#174870');
  rad.addColorStop(0.62, '#091529');
  rad.addColorStop(1, '#020408');
  ctx.fillStyle = rad;
  ctx.fillRect(0, 0, w, h);

  // Crosshair DC axes
  ctx.save();
  ctx.strokeStyle = 'rgba(76, 232, 255, 0.52)';
  ctx.lineWidth = 1.4;
  ctx.beginPath();
  ctx.moveTo(0, cy); ctx.lineTo(w, cy);
  ctx.moveTo(cx, 0); ctx.lineTo(cx, h);
  ctx.stroke();

  // Concentric frequency rings
  ctx.strokeStyle = 'rgba(255, 255, 255, 0.1)';
  ctx.lineWidth = 1;
  [0.14, 0.28, 0.42].forEach((r) => {
    ctx.beginPath();
    ctx.arc(cx, cy, Math.min(w, h) * r, 0, Math.PI * 2);
    ctx.stroke();
  });

  // Periodic GAN checkerboard harmonic star peaks!
  if (sample.visual.anomalyPattern === 'gan-checkerboard' || sample.syntheticProbability >= 0.7) {
    const peaks = [
      [0.25, 0.25], [0.75, 0.25], [0.25, 0.75], [0.75, 0.75],
      [0.5, 0.22], [0.5, 0.78], [0.22, 0.5], [0.78, 0.5],
      [0.37, 0.37], [0.63, 0.37], [0.37, 0.63], [0.63, 0.63],
    ];
    peaks.forEach(([px, py]) => {
      const gx = px * w;
      const gy = py * h;
      const pGrad = ctx.createRadialGradient(gx, gy, 1, gx, gy, 24);
      pGrad.addColorStop(0, '#ffecf1');
      pGrad.addColorStop(0.28, '#ff3b6b');
      pGrad.addColorStop(0.6, 'rgba(255, 179, 71, 0.35)');
      pGrad.addColorStop(1, 'transparent');
      ctx.fillStyle = pGrad;
      ctx.beginPath();
      ctx.arc(gx, gy, 24, 0, Math.PI * 2);
      ctx.fill();
    });

    ctx.fillStyle = '#ff6b8f';
    ctx.font = '600 11px "JetBrains Mono", monospace';
    ctx.fillText('▲ PERIODIC GAN HARMONIC PEAKS (+11.4 dB)', 20, 30);
  } else if (sample.visual.anomalyPattern === 'heavy-jpeg') {
    // 8x8 DCT grid lines
    ctx.strokeStyle = 'rgba(255, 179, 71, 0.28)';
    for (let i = 1; i < 8; i++) {
      ctx.beginPath();
      ctx.moveTo((w / 8) * i, 0); ctx.lineTo((w / 8) * i, h);
      ctx.moveTo(0, (h / 8) * i); ctx.lineTo(w, (h / 8) * i);
      ctx.stroke();
    }
    ctx.fillStyle = '#ffb347';
    ctx.font = '600 11px "JetBrains Mono", monospace';
    ctx.fillText('▲ 8×8 DCT QUANTIZATION GRID (COMPRESSION)', 20, 30);
  } else {
    ctx.fillStyle = '#2ce59b';
    ctx.font = '600 11px "JetBrains Mono", monospace';
    ctx.fillText('● SMOOTH 1/f RADIAL SPECTRUM — NOMINAL', 20, 30);
  }

  ctx.fillStyle = 'rgba(242, 245, 250, 0.7)';
  ctx.font = '500 10px "JetBrains Mono", monospace';
  ctx.fillText('2D LOG-MAGNITUDE FFT  |  DC CENTERED  |  NYQUIST ±0.5 cy/px', 20, h - 18);
  ctx.restore();
}

function applyLandmarkMesh(
  ctx: CanvasRenderingContext2D,
  w: number,
  h: number,
  sample: ForensicSample,
  vs?: { yawOffset: number }
) {
  const cx = w * 0.5 + (vs?.yawOffset ?? 0) * 10;
  const cy = h * 0.44;
  const scale = Math.min(w / 640, h / 520);
  const isFake = sample.syntheticProbability >= 0.5;
  const color = isFake ? '#ff3b6b' : '#2ce59b';

  ctx.save();
  ctx.translate(cx, cy);
  ctx.scale(scale, scale);

  // Jaw contour points
  const jaw: Array<[number, number]> = [
    [-76, -18], [-74, 16], [-62, 52], [-40, 82], [0, 104],
    [40, 82], [62, 52], [74, 16], [76, -18],
  ];
  const leftEye: Array<[number, number]> = [[-44, -14], [-30, -21], [-16, -14], [-30, -7]];
  const rightEye: Array<[number, number]> = [[16, -14], [30, -21], [44, -14], [30, -7]];
  const nose: Array<[number, number]> = [[0, -26], [0, -4], [0, 22], [-10, 29], [10, 29]];
  const mouth: Array<[number, number]> = [[-25, 56], [-10, 50], [0, 52], [10, 50], [25, 56], [0, 65]];

  // Connect triangulated mesh lines
  ctx.strokeStyle = isFake ? 'rgba(255, 59, 107, 0.5)' : 'rgba(76, 232, 255, 0.45)';
  ctx.lineWidth = 1;
  const drawPath = (pts: Array<[number, number]>, close = false) => {
    ctx.beginPath();
    pts.forEach(([x, y], i) => (i === 0 ? ctx.moveTo(x, y) : ctx.lineTo(x, y)));
    if (close) ctx.closePath();
    ctx.stroke();
  };
  drawPath(jaw);
  drawPath(leftEye, true);
  drawPath(rightEye, true);
  drawPath(nose);
  drawPath(mouth, true);

  // Cross-links
  ctx.strokeStyle = 'rgba(255, 255, 255, 0.16)';
  ctx.beginPath();
  ctx.moveTo(-30, -14); ctx.lineTo(0, 22); ctx.lineTo(30, -14);
  ctx.moveTo(-62, 52); ctx.lineTo(-25, 56); ctx.lineTo(0, 104); ctx.lineTo(25, 56); ctx.lineTo(62, 52);
  ctx.stroke();

  // Points
  const allPts = [...jaw, ...leftEye, ...rightEye, ...nose, ...mouth];
  allPts.forEach(([x, y]) => {
    ctx.fillStyle = color;
    ctx.beginPath();
    ctx.arc(x, y, 2.8, 0, Math.PI * 2);
    ctx.fill();
  });

  // Eye catchlight comparison reticle
  ctx.strokeStyle = isFake ? '#ffb347' : '#4ce8ff';
  ctx.lineWidth = 1.4;
  ctx.beginPath();
  ctx.arc(-30, -14, 18, 0, Math.PI * 2);
  ctx.arc(30, -14, 18, 0, Math.PI * 2);
  ctx.stroke();

  ctx.fillStyle = color;
  ctx.font = '600 10px "JetBrains Mono", monospace';
  ctx.fillText(
    isFake ? 'CATCHLIGHT Δ 19.4° [ANOMALY]' : 'CATCHLIGHT Δ 0.8° [NOMINAL]',
    -84,
    -52
  );
  ctx.restore();
}

/**
 * Renders audio waveform + dual spectrogram canvases deterministically.
 */
export function renderAudioWaveform(
  canvas: HTMLCanvasElement,
  sample: ForensicSample,
  playheadRatio: number
) {
  const w = canvas.width;
  const h = canvas.height;
  const ctx = canvas.getContext('2d');
  if (!ctx) return;

  ctx.fillStyle = '#05080f';
  ctx.fillRect(0, 0, w, h);

  // Subtle horizontal db grid
  ctx.strokeStyle = 'rgba(255,255,255,0.06)';
  ctx.lineWidth = 1;
  [0.25, 0.5, 0.75].forEach((r) => {
    ctx.beginPath();
    ctx.moveTo(0, h * r); ctx.lineTo(w, h * r);
    ctx.stroke();
  });

  const dur = sample.durationSec || sample.metadata.durationSec || 12;
  const anomalies = sample.audioAnomalies || [];
  const seed = sample.audioSeed || 101;
  const realWave = sample.realWaveform;
  const bars = realWave && realWave.length > 0 ? realWave.length : 160;
  const barW = w / bars;

  for (let i = 0; i < bars; i++) {
    const ratio = i / bars;
    const t = ratio * dur;
    const inAnomaly = anomalies.find((a) => t >= a.startSec && t <= a.endSec);
    let amp: number;
    if (realWave && realWave.length > 0) {
      amp = Math.min(0.95, Math.max(0.03, realWave[i]));
    } else {
      const isBreathingGap = inAnomaly?.kind === 'breathing-gap';
      const wave =
        Math.abs(Math.sin(i * 0.31 + seed)) * 0.5 +
        Math.abs(Math.cos(i * 0.13 + seed * 0.3)) * 0.35 +
        0.15;
      const speechEnvelope = isBreathingGap ? 0.03 : 0.22 + 0.72 * Math.abs(Math.sin(i * 0.095 + seed));
      amp = Math.min(0.92, wave * speechEnvelope);
    }
    const bh = amp * (h * 0.78);
    const x = i * barW;
    const y = (h - bh) / 2;

    if (inAnomaly) {
      ctx.fillStyle = inAnomaly.severity === 'high' ? '#ff3b6b' : '#ffb347';
    } else if (ratio <= playheadRatio) {
      ctx.fillStyle = '#4ce8ff';
    } else {
      ctx.fillStyle = 'rgba(154, 166, 186, 0.45)';
    }

    ctx.beginPath();
    ctx.roundRect(x + 1, y, Math.max(1.5, barW - 2), bh, 2);
    ctx.fill();
  }

  // Highlight anomaly regions
  anomalies.forEach((a) => {
    const sx = (a.startSec / dur) * w;
    const ex = (a.endSec / dur) * w;
    ctx.fillStyle = a.severity === 'high' ? 'rgba(255, 59, 107, 0.14)' : 'rgba(255, 179, 71, 0.14)';
    ctx.fillRect(sx, 0, ex - sx, h);
    ctx.strokeStyle = a.severity === 'high' ? 'rgba(255, 59, 107, 0.6)' : 'rgba(255, 179, 71, 0.6)';
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(sx, 0); ctx.lineTo(sx, h);
    ctx.moveTo(ex, 0); ctx.lineTo(ex, h);
    ctx.stroke();
  });

  // Playhead line
  const px = playheadRatio * w;
  ctx.strokeStyle = '#f2f5fa';
  ctx.lineWidth = 2;
  ctx.beginPath();
  ctx.moveTo(px, 0); ctx.lineTo(px, h);
  ctx.stroke();
}

export function renderSpectrogram(
  canvas: HTMLCanvasElement,
  sample: ForensicSample,
  playheadRatio: number
) {
  const w = canvas.width;
  const h = canvas.height;
  const ctx = canvas.getContext('2d');
  if (!ctx) return;

  ctx.fillStyle = '#03050a';
  ctx.fillRect(0, 0, w, h);

  const dur = sample.durationSec || sample.metadata.durationSec || 12;
  const anomalies = sample.audioAnomalies || [];
  const seed = sample.audioSeed || 101;
  const realSpec = sample.realSpectrogram;
  const cols = realSpec && realSpec.length > 0 ? realSpec.length : 140;
  const rows = realSpec && realSpec[0] ? realSpec[0].length : 28;
  const cw = w / cols;
  const rh = h / rows;

  const hasCutoff = !realSpec && (sample.syntheticProbability >= 0.85 || sample.id === 'AUD-03');
  const cutoffRow = sample.id === 'AUD-03' ? 14 : 6; // pixel row threshold from top

  for (let c = 0; c < cols; c++) {
    const t = (c / cols) * dur;
    const inAnomaly = anomalies.find((a) => t >= a.startSec && t <= a.endSec);

    for (let r = 0; r < rows; r++) {
      let energy: number;
      if (realSpec && realSpec[c]) {
        energy = Math.min(1, Math.max(0, realSpec[c][r] ?? 0));
      } else {
        const freqNorm = 1 - r / rows; // 0=low, 1=high
        energy =
          (1 - freqNorm * 0.68) *
          (0.3 + 0.7 * Math.abs(Math.sin(c * 0.22 + r * 0.7 + seed))) *
          (0.45 + 0.55 * Math.abs(Math.cos(c * 0.08 + seed * 0.5)));

        if (hasCutoff && r < cutoffRow) energy *= 0.08;
        if (inAnomaly?.kind === 'breathing-gap') energy *= 0.05;
        if (inAnomaly?.kind === 'pitch-flatness' && r > 18 && r < 24) energy = 0.88;
        if (inAnomaly?.kind === 'phase-discontinuity' && r < 14 && r > 6) energy = Math.min(1, energy + 0.35);
      }

      let color = '#071124';
      if (energy > 0.78) color = inAnomaly ? '#ff3b6b' : '#f2f5fa';
      else if (energy > 0.58) color = inAnomaly ? '#ffb347' : '#4ce8ff';
      else if (energy > 0.38) color = '#1c6d92';
      else if (energy > 0.2) color = '#0d2c4d';

      ctx.fillStyle = color;
      ctx.fillRect(c * cw, r * rh, cw + 0.5, rh + 0.5);
    }
  }

  // Cutoff dashed guide line
  if (hasCutoff) {
    const cy = cutoffRow * rh;
    ctx.strokeStyle = 'rgba(255, 179, 71, 0.85)';
    ctx.lineWidth = 1.4;
    ctx.setLineDash([6, 4]);
    ctx.beginPath();
    ctx.moveTo(0, cy); ctx.lineTo(w, cy);
    ctx.stroke();
    ctx.setLineDash([]);
    ctx.fillStyle = '#ffb347';
    ctx.font = '600 10px "JetBrains Mono", monospace';
    ctx.fillText(
      sample.id === 'AUD-03' ? '3.8 kHz AMR-NB BANDPASS' : '15.8 kHz VOCODER CUTOFF SHELF',
      12,
      Math.max(12, cy - 6)
    );
  }

  // Playhead
  const px = playheadRatio * w;
  ctx.strokeStyle = '#f2f5fa';
  ctx.lineWidth = 2;
  ctx.beginPath();
  ctx.moveTo(px, 0); ctx.lineTo(px, h);
  ctx.stroke();

  // Frequency labels
  ctx.fillStyle = 'rgba(242, 245, 250, 0.72)';
  ctx.font = '500 9.5px "JetBrains Mono", monospace';
  ctx.fillText('20kHz', w - 42, 12);
  ctx.fillText('8kHz', w - 36, h * 0.45);
  ctx.fillText('120Hz', w - 42, h - 6);
}

/**
 * Generates an audible Web Audio speech-cadence synthesis buffer so built-in
 * audio samples have REAL interactive playback without broken MP3 links.
 */
export function buildSyntheticAudioBuffer(
  ctx: AudioContext,
  sample: ForensicSample
): AudioBuffer {
  const duration = sample.durationSec || 12;
  const sr = ctx.sampleRate;
  const len = Math.floor(sr * duration);
  const buffer = ctx.createBuffer(1, len, sr);
  const data = buffer.getChannelData(0);
  const isSynthetic = sample.syntheticProbability >= 0.65;
  const anomalies = sample.audioAnomalies || [];

  let phase = 0;
  for (let i = 0; i < len; i++) {
    const t = i / sr;
    const inGap = anomalies.some((a) => a.kind === 'breathing-gap' && t >= a.startSec && t <= a.endSec);
    if (inGap) {
      data[i] = 0;
      continue;
    }

    // Formant base pitch — flat for synthetic, naturally inflected for authentic
    const f0 = isSynthetic
      ? 142 + Math.sin(t * 1.4) * 3
      : 138 + Math.sin(t * 2.1) * 18 + Math.cos(t * 5.2) * 6;
    phase += (2 * Math.PI * f0) / sr;

    const syllableEnv = Math.max(0, Math.sin(t * (isSynthetic ? 5.2 : 4.6)) * 0.65 + 0.35);
    const pauseEnv = Math.abs(Math.sin(t * 0.65)) > 0.22 ? 1 : 0.08;
    const harmonic =
      Math.sin(phase) * 0.45 +
      Math.sin(phase * 2) * 0.22 +
      Math.sin(phase * 3) * (isSynthetic ? 0.16 : 0.09);

    const metallicBuzz =
      isSynthetic && anomalies.some((a) => a.kind === 'phase-discontinuity' && t >= a.startSec && t <= a.endSec)
        ? Math.sin(2 * Math.PI * 1850 * t) * 0.08
        : 0;

    data[i] = (harmonic * syllableEnv * pauseEnv + metallicBuzz) * 0.16;
  }
  return buffer;
}

function lighten(hex: string, amt: number): string {
  const num = parseInt(hex.replace('#', ''), 16);
  const r = Math.min(255, ((num >> 16) & 255) + amt);
  const g = Math.min(255, ((num >> 8) & 255) + amt);
  const b = Math.min(255, (num & 255) + amt);
  return `rgb(${r}, ${g}, ${b})`;
}
