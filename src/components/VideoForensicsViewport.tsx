import React, { useEffect, useRef, useState } from 'react';
import {
  Play,
  Pause,
  SkipBack,
  SkipForward,
  Upload,
  AlertTriangle,
} from 'lucide-react';
import { EvidenceItem, ForensicSample } from '../types/forensics';
import { renderPortraitLayer } from '../utils/visualGenerators';
import { OpticalScanOverlay } from './OpticalScanOverlay';

interface VideoForensicsViewportProps {
  sample: ForensicSample;
  highlightedEvidence: EvidenceItem | null;
  scanning: boolean;
  scanProgress: number;
  onUploadFile: (file: File) => void;
}

export const VideoForensicsViewport: React.FC<VideoForensicsViewportProps> = ({
  sample,
  highlightedEvidence,
  scanning,
  scanProgress,
  onUploadFile,
}) => {
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const videoElRef = useRef<HTMLVideoElement>(null);
  const fileInputRef = useRef<HTMLInputElement>(null);

  const frames = sample.videoFrames || [];
  const totalFrames = Math.max(1, frames.length);
  const [frameIndex, setFrameIndex] = useState(0);
  const [playing, setPlaying] = useState(false);

  const currentMetric = frames[frameIndex] || {
    frameIndex: 0,
    timeSec: 0,
    authenticity: 1 - sample.syntheticProbability,
    blinkNaturalness: 0.8,
    lipSyncDriftMs: 22,
    headPoseJitter: 1.5,
    flagged: false,
  };

  useEffect(() => {
    setPlaying(false);
    setFrameIndex(0);
  }, [sample.id]);

  // Jump to flagged frame when evidence item clicked
  useEffect(() => {
    const idx = highlightedEvidence?.region?.frameIndex;
    if (typeof idx === 'number') {
      setPlaying(false);
      const target = Math.max(0, Math.min(totalFrames - 1, idx));
      setFrameIndex(target);
      if (videoElRef.current && videoElRef.current.duration) {
        videoElRef.current.currentTime = (target / totalFrames) * videoElRef.current.duration;
      }
    }
  }, [highlightedEvidence, totalFrames]);

  // Playback loop for procedural video frames
  useEffect(() => {
    if (!playing || (sample.isUserUpload && sample.objectUrl)) return;
    const id = window.setInterval(() => {
      setFrameIndex((prev) => (prev + 1) % totalFrames);
    }, 100);
    return () => window.clearInterval(id);
  }, [playing, totalFrames, sample.isUserUpload, sample.objectUrl]);

  // Draw current video frame canvas
  useEffect(() => {
    if (sample.isUserUpload && sample.objectUrl) return;
    if (!canvasRef.current) return;
    const blinkAmount = currentMetric.blinkNaturalness > 0.88 && frameIndex % 22 < 2 ? 0.92 : 0;
    const mouthOpen = Math.abs(Math.sin(frameIndex * 0.55)) * 0.8;
    const yawOffset = Math.sin(frameIndex * 0.14) * (currentMetric.headPoseJitter / 4);
    renderPortraitLayer(canvasRef.current, sample, 'original', {
      width: 720,
      height: 440,
      videoState: {
        frameIndex,
        blinkAmount,
        mouthOpen,
        yawOffset,
        glitch: currentMetric.flagged,
      },
    });
  }, [sample, frameIndex, currentMetric]);

  const togglePlay = () => {
    if (sample.isUserUpload && videoElRef.current) {
      if (playing) {
        videoElRef.current.pause();
        setPlaying(false);
      } else {
        videoElRef.current.play().catch(() => {});
        setPlaying(true);
      }
    } else {
      setPlaying((v) => !v);
    }
  };

  const flaggedFrames = frames.filter((f) => f.flagged);
  // Pick concise key anomaly timestamp markers
  const anomalyClusters: Array<{ frameIndex: number; timeSec: number; drift: number }> = [];
  for (const f of flaggedFrames) {
    const last = anomalyClusters[anomalyClusters.length - 1];
    if (!last || f.frameIndex - last.frameIndex > 8) {
      anomalyClusters.push({ frameIndex: f.frameIndex, timeSec: f.timeSec, drift: f.lipSyncDriftMs });
    }
  }

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: 14 }}>
      {/* Transport Bar */}
      <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', gap: 10, flexWrap: 'wrap' }}>
        <div style={{ display: 'flex', alignItems: 'center', gap: 6 }}>
          <button
            type="button"
            className="glass-btn glass-btn-sm"
            aria-label="Previous frame"
            onClick={() => {
              setPlaying(false);
              setFrameIndex((i) => Math.max(0, i - 1));
            }}
          >
            <SkipBack size={13} aria-hidden="true" />
          </button>
          <button type="button" className="glass-btn glass-btn-primary glass-btn-sm" onClick={togglePlay}>
            {playing ? <Pause size={14} aria-hidden="true" /> : <Play size={14} aria-hidden="true" />}
            <span>{playing ? 'Pause' : 'Play'}</span>
          </button>
          <button
            type="button"
            className="glass-btn glass-btn-sm"
            aria-label="Next frame"
            onClick={() => {
              setPlaying(false);
              setFrameIndex((i) => Math.min(totalFrames - 1, i + 1));
            }}
          >
            <SkipForward size={13} aria-hidden="true" />
          </button>
          <span className="glass-pill mono">
            F{String(frameIndex + 1).padStart(2, '0')}/{totalFrames} · {currentMetric.timeSec.toFixed(2)}s
          </span>
        </div>

        <button
          type="button"
          className="glass-btn glass-btn-sm"
          onClick={() => fileInputRef.current?.click()}
        >
          <Upload size={13} aria-hidden="true" />
          <span>Upload Video</span>
        </button>
        <input
          ref={fileInputRef}
          type="file"
          accept="video/*"
          className="visually-hidden"
          onChange={(e) => {
            const f = e.target.files?.[0];
            if (f) onUploadFile(f);
            e.target.value = '';
          }}
        />
      </div>

      {/* Video Stage */}
      <div
        style={{
          position: 'relative',
          aspectRatio: '16 / 9.8',
          borderRadius: 18,
          overflow: 'hidden',
          background: '#05070c',
          border: currentMetric.flagged
            ? '1.5px solid rgba(255,59,107,0.65)'
            : '1px solid rgba(255,255,255,0.12)',
        }}
      >
        {sample.isUserUpload && sample.objectUrl ? (
          <video
            ref={videoElRef}
            src={sample.objectUrl}
            style={{ width: '100%', height: '100%', objectFit: 'cover' }}
            onTimeUpdate={(e) => {
              if (e.currentTarget.duration > 0) {
                const idx = Math.floor(
                  (e.currentTarget.currentTime / e.currentTarget.duration) * (totalFrames - 1)
                );
                setFrameIndex(Math.max(0, Math.min(totalFrames - 1, idx)));
              }
            }}
            onEnded={() => setPlaying(false)}
          />
        ) : (
          <canvas
            ref={canvasRef}
            style={{ width: '100%', height: '100%', display: 'block', objectFit: 'cover' }}
            aria-label={`Video frame ${frameIndex + 1} of ${sample.title}`}
          />
        )}

        {/* Frame Overlay HUD */}
        <div
          style={{
            position: 'absolute',
            top: 12,
            left: 14,
            right: 14,
            display: 'flex',
            justifyContent: 'space-between',
            pointerEvents: 'none',
          }}
        >
          <span
            className="glass-pill mono"
            style={{
              background: 'rgba(5,8,14,0.78)',
              color: currentMetric.flagged ? '#ff6b8f' : '#2ce59b',
              borderColor: currentMetric.flagged
                ? 'rgba(255,59,107,0.5)'
                : 'rgba(44,229,155,0.45)',
            }}
          >
            {currentMetric.flagged ? '● FLAGGED FRAME' : '● FRAME NOMINAL'} ·{' '}
            {Math.round(currentMetric.authenticity * 100)}% AUTH
          </span>
          <span className="glass-pill mono" style={{ background: 'rgba(5,8,14,0.78)' }}>
            AV DRIFT {currentMetric.lipSyncDriftMs} ms
          </span>
        </div>

        <OpticalScanOverlay active={scanning} modality="video" progress={scanProgress} />
      </div>

      {/* Color-Coded Per-Frame Authenticity Strip */}
      <div>
        <div style={{ display: 'flex', justifyContent: 'space-between', marginBottom: 6 }}>
          <span className="mono muted" style={{ fontSize: 10.5, letterSpacing: '0.06em' }}>
            PER-FRAME AUTHENTICITY TIMELINE (MINT → AMBER → CRIMSON)
          </span>
          <span className="mono muted" style={{ fontSize: 10.5 }}>
            {flaggedFrames.length} flagged / {totalFrames} frames
          </span>
        </div>
        <div
          style={{
            display: 'flex',
            height: 22,
            borderRadius: 8,
            overflow: 'hidden',
            border: '1px solid rgba(255,255,255,0.12)',
            gap: 1,
            background: '#05080f',
          }}
        >
          {frames.map((f) => {
            const color =
              f.authenticity >= 0.72
                ? '#2ce59b'
                : f.authenticity >= 0.48
                  ? '#ffb347'
                  : '#ff3b6b';
            const isActive = f.frameIndex === frameIndex;
            return (
              <button
                key={f.frameIndex}
                type="button"
                aria-label={`Jump to frame ${f.frameIndex + 1} (${Math.round(f.authenticity * 100)}% authentic)`}
                onClick={() => {
                  setPlaying(false);
                  setFrameIndex(f.frameIndex);
                }}
                style={{
                  flex: 1,
                  border: 0,
                  padding: 0,
                  background: color,
                  opacity: isActive ? 1 : 0.62,
                  boxShadow: isActive ? 'inset 0 0 0 2px #fff' : 'none',
                  cursor: 'pointer',
                }}
              />
            );
          })}
        </div>
        <input
          type="range"
          aria-label="Scrub video frames"
          className="glass-slider"
          min={0}
          max={totalFrames - 1}
          value={frameIndex}
          style={
            {
              '--attr-min': 0,
              '--attr-max': totalFrames - 1,
              '--control-value': frameIndex,
              marginTop: 4,
            } as React.CSSProperties
          }
          onChange={(e) => {
            setPlaying(false);
            const idx = Number(e.target.value);
            setFrameIndex(idx);
            if (videoElRef.current && videoElRef.current.duration) {
              videoElRef.current.currentTime = (idx / totalFrames) * videoElRef.current.duration;
            }
          }}
        />
      </div>

      {/* Synchronized Mini Telemetry Graphs */}
      <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(190px, 1fr))', gap: 10 }}>
        <MiniSparkGraph
          title="Blink-Rate Naturalness"
          value={`${Math.round(currentMetric.blinkNaturalness * 100)}%`}
          color="#2ce59b"
          values={frames.map((f) => f.blinkNaturalness)}
          maxVal={1}
          currentIndex={frameIndex}
          onSelect={(i) => {
            setPlaying(false);
            setFrameIndex(i);
          }}
        />
        <MiniSparkGraph
          title="Lip-Sync Drift"
          value={`${currentMetric.lipSyncDriftMs} ms`}
          color="#ffb347"
          values={frames.map((f) => f.lipSyncDriftMs)}
          maxVal={180}
          currentIndex={frameIndex}
          onSelect={(i) => {
            setPlaying(false);
            setFrameIndex(i);
          }}
        />
        <MiniSparkGraph
          title="Head-Pose Jitter"
          value={`${currentMetric.headPoseJitter.toFixed(1)}°`}
          color="#4ce8ff"
          values={frames.map((f) => f.headPoseJitter)}
          maxVal={10}
          currentIndex={frameIndex}
          onSelect={(i) => {
            setPlaying(false);
            setFrameIndex(i);
          }}
        />
      </div>

      {/* Clickable Anomaly Timestamps */}
      {anomalyClusters.length > 0 && (
        <div style={{ display: 'flex', flexWrap: 'wrap', gap: 8, alignItems: 'center' }}>
          <span className="mono muted" style={{ fontSize: 10.5 }}>JUMP TO ANOMALY:</span>
          {anomalyClusters.map((c) => (
            <button
              key={c.frameIndex}
              type="button"
              className="glass-btn glass-btn-sm"
              style={{
                borderColor: 'rgba(255,59,107,0.45)',
                background: 'rgba(255,59,107,0.12)',
              }}
              onClick={() => {
                setPlaying(false);
                setFrameIndex(c.frameIndex);
              }}
            >
              <AlertTriangle size={12} color="#ff6b8f" aria-hidden="true" />
              <span className="mono">{c.timeSec.toFixed(1)}s (F{c.frameIndex + 1})</span>
              <span className="muted" style={{ fontSize: 10.5 }}>+{c.drift}ms</span>
            </button>
          ))}
        </div>
      )}
    </div>
  );
};

interface MiniSparkGraphProps {
  title: string;
  value: string;
  color: string;
  values: number[];
  maxVal: number;
  currentIndex: number;
  onSelect: (index: number) => void;
}

const MiniSparkGraph: React.FC<MiniSparkGraphProps> = ({
  title,
  value,
  color,
  values,
  maxVal,
  currentIndex,
  onSelect,
}) => {
  const w = 220;
  const h = 54;
  const pts = values
    .map((v, i) => {
      const x = (i / Math.max(1, values.length - 1)) * w;
      const y = h - 4 - (Math.min(maxVal, Math.max(0, v)) / maxVal) * (h - 10);
      return `${x.toFixed(1)},${y.toFixed(1)}`;
    })
    .join(' ');
  const cx = (currentIndex / Math.max(1, values.length - 1)) * w;

  return (
    <div
      style={{
        padding: '10px 12px',
        borderRadius: 12,
        background: 'rgba(255,255,255,0.03)',
        border: '1px solid rgba(255,255,255,0.09)',
      }}
    >
      <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'baseline', marginBottom: 6 }}>
        <span style={{ fontSize: 11, color: '#9aa6ba' }}>{title}</span>
        <span className="mono" style={{ fontSize: 12.5, fontWeight: 600, color }}>
          {value}
        </span>
      </div>
      <svg
        viewBox={`0 0 ${w} ${h}`}
        style={{ width: '100%', height: 48, cursor: 'pointer', display: 'block' }}
        onClick={(e) => {
          const rect = e.currentTarget.getBoundingClientRect();
          const ratio = Math.max(0, Math.min(1, (e.clientX - rect.left) / rect.width));
          onSelect(Math.round(ratio * (values.length - 1)));
        }}
        role="img"
        aria-label={`${title} timeline graph, current value ${value}`}
      >
        <polyline fill="none" stroke={color} strokeWidth="2" strokeOpacity="0.9" points={pts} />
        <line x1={cx} y1={0} x2={cx} y2={h} stroke="#f2f5fa" strokeWidth="1.5" strokeDasharray="3 2" />
      </svg>
    </div>
  );
};
