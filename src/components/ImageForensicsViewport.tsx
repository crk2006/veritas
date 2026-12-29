import React, { useEffect, useRef, useState } from 'react';
import {
  Eye,
  Flame,
  Activity,
  ScanFace,
  ZoomIn,
  ZoomOut,
  Search,
  Columns2,
  Upload,
} from 'lucide-react';
import { EvidenceItem, ForensicSample } from '../types/forensics';
import { ImageLayer, renderPortraitLayer } from '../utils/visualGenerators';
import { OpticalScanOverlay } from './OpticalScanOverlay';

interface ImageForensicsViewportProps {
  sample: ForensicSample;
  activeLayer: ImageLayer;
  onChangeLayer: (layer: ImageLayer) => void;
  highlightedEvidence: EvidenceItem | null;
  scanning: boolean;
  scanProgress: number;
  onUploadFile: (file: File) => void;
}

const LAYERS: Array<{ id: ImageLayer; label: string; icon: React.ReactNode }> = [
  { id: 'original', label: 'Original', icon: <Eye size={13} aria-hidden="true" /> },
  { id: 'ela', label: 'ELA Heatmap', icon: <Flame size={13} aria-hidden="true" /> },
  { id: 'fft', label: 'FFT Spectrum', icon: <Activity size={13} aria-hidden="true" /> },
  { id: 'landmarks', label: 'Landmark Mesh', icon: <ScanFace size={13} aria-hidden="true" /> },
];

export const ImageForensicsViewport: React.FC<ImageForensicsViewportProps> = ({
  sample,
  activeLayer,
  onChangeLayer,
  highlightedEvidence,
  scanning,
  scanProgress,
  onUploadFile,
}) => {
  const baseCanvasRef = useRef<HTMLCanvasElement>(null);
  const overlayCanvasRef = useRef<HTMLCanvasElement>(null);
  const loupeCanvasRef = useRef<HTMLCanvasElement>(null);
  const stageRef = useRef<HTMLDivElement>(null);
  const fileInputRef = useRef<HTMLInputElement>(null);

  const [uploadedImg, setUploadedImg] = useState<HTMLImageElement | null>(null);
  const [zoom, setZoom] = useState(1);
  const [loupeEnabled, setLoupeEnabled] = useState(false);
  const [loupePos, setLoupePos] = useState<{ x: number; y: number; active: boolean }>({
    x: 0.5,
    y: 0.5,
    active: false,
  });
  const [splitMode, setSplitMode] = useState(false);
  const [splitPct, setSplitPct] = useState(50);
  const [dragOver, setDragOver] = useState(false);

  // Load real uploaded image if present
  useEffect(() => {
    if (!sample.objectUrl || sample.modality !== 'image') {
      setUploadedImg(null);
      return;
    }
    const img = new Image();
    img.onload = () => setUploadedImg(img);
    img.src = sample.objectUrl;
  }, [sample.objectUrl, sample.modality]);

  // Render original base canvas + active forensic overlay canvas
  useEffect(() => {
    if (baseCanvasRef.current) {
      renderPortraitLayer(baseCanvasRef.current, sample, 'original', {
        width: 720,
        height: 540,
        uploadedImg,
      });
    }
    if (overlayCanvasRef.current) {
      renderPortraitLayer(overlayCanvasRef.current, sample, activeLayer, {
        width: 720,
        height: 540,
        uploadedImg,
      });
    }
  }, [sample, activeLayer, uploadedImg]);

  // Render optical magnifier loupe crop around pointer
  useEffect(() => {
    if (!loupeEnabled || !loupePos.active || !loupeCanvasRef.current) return;
    const src = activeLayer === 'original' ? baseCanvasRef.current : overlayCanvasRef.current;
    if (!src) return;
    const lCanvas = loupeCanvasRef.current;
    const ctx = lCanvas.getContext('2d');
    if (!ctx) return;

    const lSize = 156;
    lCanvas.width = lSize;
    lCanvas.height = lSize;
    const mag = 2.6;
    const sampleW = lSize / mag;
    const sampleH = lSize / mag;
    const sx = Math.max(0, Math.min(src.width - sampleW, loupePos.x * src.width - sampleW / 2));
    const sy = Math.max(0, Math.min(src.height - sampleH, loupePos.y * src.height - sampleH / 2));

    ctx.clearRect(0, 0, lSize, lSize);
    ctx.drawImage(src, sx, sy, sampleW, sampleH, 0, 0, lSize, lSize);

    // Subtle precision crosshair inside loupe
    ctx.strokeStyle = 'rgba(76, 232, 255, 0.55)';
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(lSize / 2 - 10, lSize / 2);
    ctx.lineTo(lSize / 2 + 10, lSize / 2);
    ctx.moveTo(lSize / 2, lSize / 2 - 10);
    ctx.lineTo(lSize / 2, lSize / 2 + 10);
    ctx.stroke();
  }, [loupeEnabled, loupePos, activeLayer, sample, uploadedImg]);

  const handlePointerMove = (e: React.PointerEvent<HTMLDivElement>) => {
    if (!stageRef.current) return;
    const rect = stageRef.current.getBoundingClientRect();
    const x = Math.max(0, Math.min(1, (e.clientX - rect.left) / rect.width));
    const y = Math.max(0, Math.min(1, (e.clientY - rect.top) / rect.height));
    setLoupePos({ x, y, active: true });
  };

  const handleDrop = (e: React.DragEvent) => {
    e.preventDefault();
    setDragOver(false);
    const f = e.dataTransfer.files?.[0];
    if (f && f.type.startsWith('image/')) onUploadFile(f);
  };

  const region = highlightedEvidence?.region;
  const hasRegionBox =
    region &&
    typeof region.x === 'number' &&
    typeof region.y === 'number' &&
    typeof region.w === 'number' &&
    typeof region.h === 'number';

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: 12 }}>
      {/* Top Optical Controls Toolbar */}
      <div
        style={{
          display: 'flex',
          alignItems: 'center',
          justifyContent: 'space-between',
          gap: 10,
          flexWrap: 'wrap',
        }}
      >
        <div className="segmented-tabs" role="tablist" aria-label="Optical inspection layers">
          {LAYERS.map((l) => (
            <button
              key={l.id}
              type="button"
              role="tab"
              aria-selected={activeLayer === l.id}
              className="segmented-tab"
              onClick={() => onChangeLayer(l.id)}
            >
              {l.icon}
              <span>{l.label}</span>
            </button>
          ))}
        </div>

        <div style={{ display: 'flex', alignItems: 'center', gap: 6, flexWrap: 'wrap' }}>
          <button
            type="button"
            className={`glass-btn glass-btn-sm ${loupeEnabled ? 'glass-btn-active' : ''}`}
            aria-pressed={loupeEnabled}
            onClick={() => setLoupeEnabled((v) => !v)}
          >
            <Search size={13} aria-hidden="true" />
            <span>Loupe</span>
          </button>
          <button
            type="button"
            className={`glass-btn glass-btn-sm ${splitMode ? 'glass-btn-active' : ''}`}
            aria-pressed={splitMode}
            onClick={() => {
              if (!splitMode && activeLayer === 'original') onChangeLayer('ela');
              setSplitMode((v) => !v);
            }}
          >
            <Columns2 size={13} aria-hidden="true" />
            <span>Split Compare</span>
          </button>
          <div style={{ display: 'inline-flex', alignItems: 'center', gap: 4 }}>
            <button
              type="button"
              className="glass-btn glass-btn-sm"
              aria-label="Zoom out"
              disabled={zoom <= 1}
              onClick={() => setZoom((z) => Math.max(1, Number((z - 0.25).toFixed(2))))}
            >
              <ZoomOut size={13} aria-hidden="true" />
            </button>
            <span className="mono muted" style={{ fontSize: 11, minWidth: 38, textAlign: 'center' }}>
              {Math.round(zoom * 100)}%
            </span>
            <button
              type="button"
              className="glass-btn glass-btn-sm"
              aria-label="Zoom in"
              disabled={zoom >= 2.25}
              onClick={() => setZoom((z) => Math.min(2.25, Number((z + 0.25).toFixed(2))))}
            >
              <ZoomIn size={13} aria-hidden="true" />
            </button>
          </div>
          <button
            type="button"
            className="glass-btn glass-btn-sm"
            onClick={() => fileInputRef.current?.click()}
          >
            <Upload size={13} aria-hidden="true" />
            <span>Upload Image</span>
          </button>
          <input
            ref={fileInputRef}
            type="file"
            accept="image/*"
            className="visually-hidden"
            onChange={(e) => {
              const f = e.target.files?.[0];
              if (f) onUploadFile(f);
              e.target.value = '';
            }}
          />
        </div>
      </div>

      {/* Main Optical Viewport Stage */}
      <div
        ref={stageRef}
        onDragOver={(e) => {
          e.preventDefault();
          setDragOver(true);
        }}
        onDragLeave={() => setDragOver(false)}
        onDrop={handleDrop}
        onPointerMove={handlePointerMove}
        onPointerLeave={() => setLoupePos((p) => ({ ...p, active: false }))}
        style={{
          position: 'relative',
          aspectRatio: '4 / 3',
          width: '100%',
          borderRadius: 18,
          overflow: 'hidden',
          background: '#05070c',
          border: dragOver ? '2px dashed #4ce8ff' : '1px solid rgba(255,255,255,0.12)',
          boxShadow: 'inset 0 0 40px rgba(0,0,0,0.65)',
          cursor: loupeEnabled ? 'none' : zoom > 1 ? 'grab' : 'crosshair',
        }}
      >
        <div
          style={{
            position: 'relative',
            width: '100%',
            height: '100%',
            transform: `scale(${zoom})`,
            transformOrigin: `${loupePos.x * 100}% ${loupePos.y * 100}%`,
            transition: 'transform 220ms ease-out',
          }}
        >
          {/* Base Original Canvas */}
          <canvas
            ref={baseCanvasRef}
            style={{ width: '100%', height: '100%', display: 'block', objectFit: 'cover' }}
            aria-label={`Original optical view of ${sample.title}`}
          />

          {/* Overlay Forensic Layer (full or clipped split-screen) */}
          <canvas
            ref={overlayCanvasRef}
            style={{
              position: 'absolute',
              inset: 0,
              width: '100%',
              height: '100%',
              display: activeLayer === 'original' ? 'none' : 'block',
              clipPath: splitMode ? `inset(0 0 0 ${splitPct}%)` : 'none',
            }}
            aria-label={`${activeLayer.toUpperCase()} forensic layer`}
          />

          {/* Clickable Evidence Highlight Bounding Box */}
          {hasRegionBox && (
            <div
              className="pulse-ring"
              style={{
                position: 'absolute',
                left: `${region.x! * 100}%`,
                top: `${region.y! * 100}%`,
                width: `${region.w! * 100}%`,
                height: `${region.h! * 100}%`,
                border: `2px solid ${
                  highlightedEvidence?.severity === 'verified'
                    ? '#2ce59b'
                    : highlightedEvidence?.severity === 'medium'
                      ? '#ffb347'
                      : '#ff3b6b'
                }`,
                borderRadius: 10,
                background:
                  highlightedEvidence?.severity === 'verified'
                    ? 'rgba(44, 229, 155, 0.08)'
                    : 'rgba(255, 59, 107, 0.1)',
                pointerEvents: 'none',
                zIndex: 8,
              }}
            >
              <span
                className="mono"
                style={{
                  position: 'absolute',
                  top: -22,
                  left: 0,
                  padding: '2px 7px',
                  borderRadius: 6,
                  fontSize: 10,
                  fontWeight: 600,
                  whiteSpace: 'nowrap',
                  background: 'rgba(6, 9, 15, 0.88)',
                  color:
                    highlightedEvidence?.severity === 'verified'
                      ? '#2ce59b'
                      : highlightedEvidence?.severity === 'medium'
                        ? '#ffb347'
                        : '#ff6b8f',
                  border: '1px solid rgba(255,255,255,0.2)',
                }}
              >
                {highlightedEvidence?.title}
              </span>
            </div>
          )}
        </div>

        {/* Split Comparison Handle Line */}
        {splitMode && activeLayer !== 'original' && (
          <div
            style={{
              position: 'absolute',
              top: 0,
              bottom: 0,
              left: `${splitPct}%`,
              width: 2,
              background: '#4ce8ff',
              boxShadow: '0 0 14px rgba(76,232,255,0.9)',
              pointerEvents: 'none',
              zIndex: 10,
            }}
          >
            <span
              className="mono"
              style={{
                position: 'absolute',
                top: 12,
                right: 10,
                fontSize: 10,
                padding: '3px 7px',
                borderRadius: 99,
                background: 'rgba(4,7,12,0.82)',
                color: '#f2f5fa',
                border: '1px solid rgba(255,255,255,0.2)',
              }}
            >
              ORIGINAL
            </span>
            <span
              className="mono"
              style={{
                position: 'absolute',
                top: 12,
                left: 10,
                fontSize: 10,
                padding: '3px 7px',
                borderRadius: 99,
                background: 'rgba(4,7,12,0.82)',
                color: '#4ce8ff',
                border: '1px solid rgba(76,232,255,0.45)',
              }}
            >
              {activeLayer.toUpperCase()}
            </span>
          </div>
        )}

        {/* Interactive Optical Magnifier Loupe */}
        {loupeEnabled && loupePos.active && !scanning && (
          <div
            aria-hidden="true"
            style={{
              position: 'absolute',
              left: `${loupePos.x * 100}%`,
              top: `${loupePos.y * 100}%`,
              width: 156,
              height: 156,
              marginLeft: -78,
              marginTop: -78,
              borderRadius: '50%',
              overflow: 'hidden',
              border: '2px solid rgba(76,232,255,0.8)',
              boxShadow:
                'inset 0 0 20px rgba(76,232,255,0.25), 0 0 0 4px rgba(255,255,255,0.12), 0 18px 42px rgba(0,0,0,0.8)',
              pointerEvents: 'none',
              zIndex: 15,
            }}
          >
            <canvas ref={loupeCanvasRef} style={{ width: '100%', height: '100%', display: 'block' }} />
            <span
              className="mono"
              style={{
                position: 'absolute',
                bottom: 8,
                left: '50%',
                transform: 'translateX(-50%)',
                fontSize: 9.5,
                padding: '1px 6px',
                borderRadius: 99,
                background: 'rgba(4,7,12,0.82)',
                color: '#4ce8ff',
              }}
            >
              2.6×
            </span>
          </div>
        )}

        {/* Bottom Optical HUD Strip */}
        <div
          style={{
            position: 'absolute',
            left: 12,
            right: 12,
            bottom: 10,
            display: 'flex',
            justifyContent: 'space-between',
            alignItems: 'center',
            gap: 8,
            pointerEvents: 'none',
            zIndex: 9,
          }}
        >
          <span
            className="glass-pill mono"
            style={{ background: 'rgba(4,6,11,0.72)', fontSize: 10 }}
          >
            {sample.metadata.resolution || '—'} · {sample.metadata.codec || '—'}
          </span>
          <span
            className="glass-pill mono"
            style={{
              background: 'rgba(4,6,11,0.72)',
              fontSize: 10,
              color:
                sample.metadata.c2paStatus === 'verified'
                  ? '#2ce59b'
                  : sample.metadata.c2paStatus === 'invalid'
                    ? '#ff6b8f'
                    : '#ffb347',
            }}
          >
            C2PA: {sample.metadata.c2paStatus.toUpperCase()}
          </span>
        </div>

        <OpticalScanOverlay active={scanning} modality="image" progress={scanProgress} />
      </div>

      {/* Split Comparison Slider Control */}
      {splitMode && activeLayer !== 'original' && (
        <div style={{ display: 'flex', alignItems: 'center', gap: 12, padding: '4px 6px' }}>
          <label htmlFor="split-compare-slider" className="mono muted" style={{ fontSize: 11, whiteSpace: 'nowrap' }}>
            Split Wipe: {splitPct}%
          </label>
          <input
            id="split-compare-slider"
            type="range"
            className="glass-slider"
            min={5}
            max={95}
            step={1}
            value={splitPct}
            style={
              {
                '--attr-min': 5,
                '--attr-max': 95,
                '--control-value': splitPct,
              } as React.CSSProperties
            }
            onChange={(e) => setSplitPct(Number(e.target.value))}
          />
        </div>
      )}

      {/* Helpful Micro-Hint */}
      <div style={{ display: 'flex', justifyContent: 'space-between', flexWrap: 'wrap', gap: 8, fontSize: 11.5 }} className="muted">
        <span>Tip: Drag &amp; drop any local image onto the viewport, or click evidence cards to pulse regions.</span>
        <span className="mono">Layer: {activeLayer.toUpperCase()}{loupeEnabled ? ' · Loupe Active' : ''}</span>
      </div>
    </div>
  );
};
