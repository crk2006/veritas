import React from 'react';
import { Check, Loader2, ScanLine } from 'lucide-react';
import { Modality } from '../types/forensics';

const STAGES_BY_MODALITY: Record<Modality, string[]> = {
  image: [
    'Spatial Artifact CNN',
    'Frequency / FFT Analyzer',
    'Error Level Analysis',
    'C2PA Provenance Check',
  ],
  audio: [
    'Voice Vocoder Detector',
    'Spectral Cutoff FFT',
    'Micro-Prosody & Breath',
    'Header Attestation',
  ],
  video: [
    'Keyframe Extraction',
    'Temporal Lip-Sync Engine',
    'Spatial Mask CNN',
    'Blink & rPPG Pulse',
  ],
  text: [
    'Zero-Width Watermark Scan',
    'Burstiness & TTR Entropy',
    'LLM Marker Phrase Audit',
    'HC3 DistilBERT Classifier',
  ],
};

interface OpticalScanOverlayProps {
  active: boolean;
  modality: Modality;
  progress: number; // 0..100
}

export const OpticalScanOverlay: React.FC<OpticalScanOverlayProps> = ({
  active,
  modality,
  progress,
}) => {
  if (!active) return null;
  const stages = STAGES_BY_MODALITY[modality];
  const stageIdx = Math.min(stages.length - 1, Math.floor((progress / 100) * stages.length));

  return (
    <div className="scan-overlay" role="status" aria-live="polite" aria-label="Analyzing media">
      <div className="scan-laser-line" aria-hidden="true" />

      <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', gap: 8, flexWrap: 'wrap' }}>
        <span className="glass-pill" style={{ borderColor: 'rgba(76,232,255,0.45)', color: '#4ce8ff' }}>
          <ScanLine size={13} aria-hidden="true" />
          <span className="mono">OPTICAL SCAN IN PROGRESS</span>
        </span>
        <span className="glass-pill mono">{Math.round(progress)}%</span>
      </div>

      <div
        style={{
          display: 'grid',
          gridTemplateColumns: 'repeat(auto-fit, minmax(150px, 1fr))',
          gap: 8,
        }}
      >
        {stages.map((label, idx) => {
          const done = idx < stageIdx || progress >= 100;
          const current = idx === stageIdx && progress < 100;
          return (
            <div
              key={label}
              style={{
                display: 'flex',
                alignItems: 'center',
                gap: 7,
                padding: '7px 10px',
                borderRadius: 10,
                background: done
                  ? 'rgba(44, 229, 155, 0.16)'
                  : current
                    ? 'rgba(76, 232, 255, 0.18)'
                    : 'rgba(8, 12, 20, 0.65)',
                border: `1px solid ${
                  done
                    ? 'rgba(44, 229, 155, 0.45)'
                    : current
                      ? 'rgba(76, 232, 255, 0.5)'
                      : 'rgba(255, 255, 255, 0.1)'
                }`,
                fontSize: 11,
                fontFamily: 'var(--font-mono)',
                color: done ? '#2ce59b' : current ? '#e8fcff' : '#9aa6ba',
              }}
            >
              {done ? (
                <Check size={12} aria-hidden="true" />
              ) : (
                <Loader2 size={12} aria-hidden="true" />
              )}
              <span>{label}</span>
            </div>
          );
        })}
      </div>
    </div>
  );
};
