import React, { useEffect, useRef, useState } from 'react';
import { Play, Pause, RotateCcw, Upload, Volume2, AlertTriangle } from 'lucide-react';
import { EvidenceItem, ForensicSample } from '../types/forensics';
import {
  buildSyntheticAudioBuffer,
  renderAudioWaveform,
  renderSpectrogram,
} from '../utils/visualGenerators';
import { OpticalScanOverlay } from './OpticalScanOverlay';

interface AudioForensicsViewportProps {
  sample: ForensicSample;
  highlightedEvidence: EvidenceItem | null;
  scanning: boolean;
  scanProgress: number;
  onUploadFile: (file: File) => void;
}

export const AudioForensicsViewport: React.FC<AudioForensicsViewportProps> = ({
  sample,
  highlightedEvidence,
  scanning,
  scanProgress,
  onUploadFile,
}) => {
  const waveRef = useRef<HTMLCanvasElement>(null);
  const specRef = useRef<HTMLCanvasElement>(null);
  const fileInputRef = useRef<HTMLInputElement>(null);
  const realAudioRef = useRef<HTMLAudioElement>(null);
  const audioCtxRef = useRef<AudioContext | null>(null);
  const sourceNodeRef = useRef<AudioBufferSourceNode | null>(null);
  const bufferRef = useRef<AudioBuffer | null>(null);
  const rafRef = useRef<number | null>(null);
  const startTimeRef = useRef<number>(0);

  const duration = sample.durationSec || sample.metadata.durationSec || 12;
  const [playing, setPlaying] = useState(false);
  const [currentTime, setCurrentTime] = useState(0);
  const [dragOver, setDragOver] = useState(false);

  const stopAll = () => {
    if (rafRef.current) cancelAnimationFrame(rafRef.current);
    if (sourceNodeRef.current) {
      try {
        sourceNodeRef.current.stop();
        sourceNodeRef.current.disconnect();
      } catch {
        // ignore
      }
      sourceNodeRef.current = null;
    }
    if (realAudioRef.current) {
      realAudioRef.current.pause();
    }
    setPlaying(false);
  };

  // Reset when sample changes
  useEffect(() => {
    stopAll();
    setCurrentTime(0);
    bufferRef.current = null;
    return () => stopAll();
  }, [sample.id]);

  // Jump playhead when clicking an evidence item
  useEffect(() => {
    const start = highlightedEvidence?.region?.startSec;
    if (typeof start === 'number') {
      seekTo(start);
    }
  }, [highlightedEvidence]);

  // Redraw waveform and spectrogram
  useEffect(() => {
    const ratio = Math.min(1, Math.max(0, currentTime / duration));
    if (waveRef.current) renderAudioWaveform(waveRef.current, sample, ratio);
    if (specRef.current) renderSpectrogram(specRef.current, sample, ratio);
  }, [sample, currentTime, duration]);

  const startSynthPlayback = (offsetSec: number) => {
    try {
      if (!audioCtxRef.current) {
        const AudioCtx = window.AudioContext || (window as unknown as { webkitAudioContext: typeof AudioContext }).webkitAudioContext;
        audioCtxRef.current = new AudioCtx();
      }
      const ctx = audioCtxRef.current;
      if (ctx.state === 'suspended') ctx.resume();
      if (!bufferRef.current) {
        bufferRef.current = buildSyntheticAudioBuffer(ctx, sample);
      }
      const src = ctx.createBufferSource();
      src.buffer = bufferRef.current;
      src.connect(ctx.destination);
      src.onended = () => {
        if (sourceNodeRef.current === src) {
          setPlaying(false);
        }
      };
      sourceNodeRef.current = src;
      startTimeRef.current = ctx.currentTime - offsetSec;
      src.start(0, Math.min(offsetSec, Math.max(0, duration - 0.05)));
      setPlaying(true);

      const tick = () => {
        const elapsed = ctx.currentTime - startTimeRef.current;
        if (elapsed >= duration) {
          setCurrentTime(duration);
          stopAll();
          return;
        }
        setCurrentTime(elapsed);
        rafRef.current = requestAnimationFrame(tick);
      };
      rafRef.current = requestAnimationFrame(tick);
    } catch {
      // Visual-only fallback if Web Audio blocked
      setPlaying(true);
      const t0 = performance.now() - offsetSec * 1000;
      const tick = () => {
        const elapsed = (performance.now() - t0) / 1000;
        if (elapsed >= duration) {
          setCurrentTime(duration);
          setPlaying(false);
          return;
        }
        setCurrentTime(elapsed);
        rafRef.current = requestAnimationFrame(tick);
      };
      rafRef.current = requestAnimationFrame(tick);
    }
  };

  const togglePlay = () => {
    if (playing) {
      stopAll();
      return;
    }
    const startAt = currentTime >= duration - 0.1 ? 0 : currentTime;
    if (sample.isUserUpload && sample.objectUrl && realAudioRef.current) {
      realAudioRef.current.currentTime = startAt;
      realAudioRef.current.play().catch(() => {});
      setPlaying(true);
    } else {
      startSynthPlayback(startAt);
    }
  };

  const seekTo = (sec: number) => {
    const clamped = Math.max(0, Math.min(duration, sec));
    const wasPlaying = playing;
    stopAll();
    setCurrentTime(clamped);
    if (sample.isUserUpload && realAudioRef.current) {
      realAudioRef.current.currentTime = clamped;
      if (wasPlaying) {
        realAudioRef.current.play().catch(() => {});
        setPlaying(true);
      }
    } else if (wasPlaying) {
      startSynthPlayback(clamped);
    }
  };

  const handleCanvasClick = (e: React.MouseEvent<HTMLCanvasElement>) => {
    const rect = e.currentTarget.getBoundingClientRect();
    const ratio = (e.clientX - rect.left) / rect.width;
    seekTo(ratio * duration);
  };

  const anomalies = sample.audioAnomalies || [];

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: 14 }}>
      {sample.isUserUpload && sample.objectUrl && (
        <audio
          ref={realAudioRef}
          src={sample.objectUrl}
          onTimeUpdate={(e) => setCurrentTime(e.currentTarget.currentTime)}
          onEnded={() => setPlaying(false)}
          className="visually-hidden"
        />
      )}

      {/* Playback & Upload Bar */}
      <div
        style={{
          display: 'flex',
          alignItems: 'center',
          justifyContent: 'space-between',
          gap: 10,
          flexWrap: 'wrap',
        }}
      >
        <div style={{ display: 'flex', alignItems: 'center', gap: 8 }}>
          <button type="button" className="glass-btn glass-btn-primary glass-btn-sm" onClick={togglePlay}>
            {playing ? <Pause size={14} aria-hidden="true" /> : <Play size={14} aria-hidden="true" />}
            <span>{playing ? 'Pause' : 'Play Sample'}</span>
          </button>
          <button
            type="button"
            className="glass-btn glass-btn-sm"
            aria-label="Restart audio"
            onClick={() => seekTo(0)}
          >
            <RotateCcw size={13} aria-hidden="true" />
          </button>
          <span className="glass-pill mono">
            <Volume2 size={12} color="#4ce8ff" aria-hidden="true" />
            {currentTime.toFixed(2)}s / {duration.toFixed(2)}s
          </span>
          {!sample.isUserUpload && (
            <span className="muted" style={{ fontSize: 11 }}>
              Web Audio synthesized cadence
            </span>
          )}
        </div>

        <button
          type="button"
          className="glass-btn glass-btn-sm"
          onClick={() => fileInputRef.current?.click()}
        >
          <Upload size={13} aria-hidden="true" />
          <span>Upload Audio</span>
        </button>
        <input
          ref={fileInputRef}
          type="file"
          accept="audio/*"
          className="visually-hidden"
          onChange={(e) => {
            const f = e.target.files?.[0];
            if (f) onUploadFile(f);
            e.target.value = '';
          }}
        />
      </div>

      {/* Dual Interactive Visualization Container */}
      <div
        onDragOver={(e) => {
          e.preventDefault();
          setDragOver(true);
        }}
        onDragLeave={() => setDragOver(false)}
        onDrop={(e) => {
          e.preventDefault();
          setDragOver(false);
          const f = e.dataTransfer.files?.[0];
          if (f && f.type.startsWith('audio/')) onUploadFile(f);
        }}
        style={{
          position: 'relative',
          borderRadius: 18,
          overflow: 'hidden',
          border: dragOver ? '2px dashed #4ce8ff' : '1px solid rgba(255,255,255,0.12)',
          background: '#05080f',
          padding: 14,
          display: 'flex',
          flexDirection: 'column',
          gap: 12,
        }}
      >
        <div>
          <div style={{ display: 'flex', justifyContent: 'space-between', marginBottom: 6 }}>
            <span className="mono muted" style={{ fontSize: 10.5, letterSpacing: '0.06em' }}>
              TIME-DOMAIN WAVEFORM (CLICK TO SEEK)
            </span>
            <span className="mono muted" style={{ fontSize: 10.5 }}>
              {sample.metadata.sampleRate || '48 kHz'} · {sample.metadata.codec}
            </span>
          </div>
          <canvas
            ref={waveRef}
            width={760}
            height={148}
            onClick={handleCanvasClick}
            style={{
              width: '100%',
              height: 148,
              borderRadius: 10,
              cursor: 'pointer',
              display: 'block',
              border: '1px solid rgba(255,255,255,0.08)',
            }}
            aria-label="Audio waveform visualization, click to seek"
          />
        </div>

        <div>
          <div style={{ display: 'flex', justifyContent: 'space-between', marginBottom: 6 }}>
            <span className="mono muted" style={{ fontSize: 10.5, letterSpacing: '0.06em' }}>
              MEL-SPECTROGRAM &amp; VOCODER PHASE MAP
            </span>
            <span className="mono muted" style={{ fontSize: 10.5 }}>
              120 Hz — 20 kHz
            </span>
          </div>
          <canvas
            ref={specRef}
            width={760}
            height={168}
            onClick={handleCanvasClick}
            style={{
              width: '100%',
              height: 168,
              borderRadius: 10,
              cursor: 'pointer',
              display: 'block',
              border: '1px solid rgba(255,255,255,0.08)',
            }}
            aria-label="Audio spectrogram visualization, click to seek"
          />
        </div>

        <OpticalScanOverlay active={scanning} modality="audio" progress={scanProgress} />
      </div>

      {/* Anomaly Marker Chips */}
      <div>
        <div className="mono muted" style={{ fontSize: 10.5, letterSpacing: '0.06em', marginBottom: 8 }}>
          FLAGGED ACOUSTIC &amp; VOCODER MARKERS ({anomalies.length})
        </div>
        {anomalies.length === 0 ? (
          <div
            style={{
              padding: '10px 14px',
              borderRadius: 12,
              background: 'rgba(44, 229, 155, 0.08)',
              border: '1px solid rgba(44, 229, 155, 0.28)',
              color: '#2ce59b',
              fontSize: 12.5,
            }}
          >
            Zero breathing gaps, pitch flatness bands, or vocoder phase discontinuities detected.
          </div>
        ) : (
          <div style={{ display: 'flex', flexWrap: 'wrap', gap: 8 }}>
            {anomalies.map((a) => (
              <button
                key={a.id}
                type="button"
                className="glass-btn glass-btn-sm"
                onClick={() => seekTo(a.startSec)}
                style={{
                  borderColor:
                    a.severity === 'high' ? 'rgba(255,59,107,0.45)' : 'rgba(255,179,71,0.45)',
                  background:
                    a.severity === 'high' ? 'rgba(255,59,107,0.12)' : 'rgba(255,179,71,0.12)',
                }}
              >
                <AlertTriangle
                  size={12}
                  color={a.severity === 'high' ? '#ff6b8f' : '#ffb347'}
                  aria-hidden="true"
                />
                <span>{a.label}</span>
                <span className="mono muted" style={{ fontSize: 10.5 }}>
                  {a.startSec.toFixed(1)}–{a.endSec.toFixed(1)}s
                </span>
              </button>
            ))}
          </div>
        )}
      </div>

      {/* Transcript Preview */}
      {sample.transcript && (
        <div
          style={{
            padding: '12px 14px',
            borderRadius: 12,
            background: 'rgba(255,255,255,0.03)',
            border: '1px solid rgba(255,255,255,0.09)',
            fontSize: 12.5,
            color: '#c7d2e2',
          }}
        >
          <div className="mono muted" style={{ fontSize: 10, letterSpacing: '0.06em', marginBottom: 4 }}>
            AUTOMATIC TRANSCRIPT EXCERPT
          </div>
          <em>{sample.transcript}</em>
        </div>
      )}
    </div>
  );
};
