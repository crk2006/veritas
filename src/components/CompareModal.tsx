import React, { useEffect, useRef } from 'react';
import { X, ArrowLeftRight } from 'lucide-react';
import { ForensicSample } from '../types/forensics';
import { classifySample } from '../services/inferenceAdapter';
import { renderPortraitLayer } from '../utils/visualGenerators';

interface CompareModalProps {
  open: boolean;
  samples: ForensicSample[];
  leftId: string;
  rightId: string;
  threshold: number;
  onChangeLeft: (id: string) => void;
  onChangeRight: (id: string) => void;
  onClose: () => void;
}

const PreviewThumb: React.FC<{ sample: ForensicSample }> = ({ sample }) => {
  const ref = useRef<HTMLCanvasElement>(null);
  useEffect(() => {
    if (ref.current) {
      renderPortraitLayer(ref.current, sample, sample.modality === 'image' ? 'original' : 'ela', {
        width: 420,
        height: 240,
      });
    }
  }, [sample]);

  if (sample.isUserUpload && sample.objectUrl && sample.modality === 'image') {
    return (
      <img
        src={sample.objectUrl}
        alt={sample.title}
        style={{ width: '100%', height: 180, objectFit: 'cover', borderRadius: 12, display: 'block' }}
      />
    );
  }
  return (
    <canvas
      ref={ref}
      style={{ width: '100%', height: 180, objectFit: 'cover', borderRadius: 12, display: 'block' }}
      aria-label={`Visual preview of ${sample.title}`}
    />
  );
};

export const CompareModal: React.FC<CompareModalProps> = ({
  open,
  samples,
  leftId,
  rightId,
  threshold,
  onChangeLeft,
  onChangeRight,
  onClose,
}) => {
  const dialogRef = useRef<HTMLDialogElement>(null);

  useEffect(() => {
    const dlg = dialogRef.current;
    if (!dlg) return;
    if (open && !dlg.open) dlg.showModal();
    if (!open && dlg.open) dlg.close();
  }, [open]);

  const left = samples.find((s) => s.id === leftId) || samples[0];
  const right = samples.find((s) => s.id === rightId) || samples[1] || samples[0];
  if (!left || !right) return null;

  const lv = classifySample(left, threshold);
  const rv = classifySample(right, threshold);
  const deltaPts = Math.round((right.syntheticProbability - left.syntheticProbability) * 100);

  return (
    <dialog
      ref={dialogRef}
      className="glass-dialog"
      aria-labelledby="compare-modal-title"
      onCancel={(e) => {
        e.preventDefault();
        onClose();
      }}
      onClick={(e) => {
        if (e.target === dialogRef.current) onClose();
      }}
    >
      <div style={{ padding: 24 }}>
        <div
          style={{
            display: 'flex',
            justifyContent: 'space-between',
            alignItems: 'center',
            gap: 12,
            marginBottom: 18,
          }}
        >
          <div style={{ display: 'flex', alignItems: 'center', gap: 10 }}>
            <ArrowLeftRight size={18} color="#4ce8ff" aria-hidden="true" />
            <h1 id="compare-modal-title" style={{ fontSize: 20 }}>
              Side-by-Side Forensic Comparison
            </h1>
          </div>
          <button
            type="button"
            className="glass-btn glass-btn-sm"
            aria-label="Close comparison dialog"
            onClick={onClose}
          >
            <X size={15} aria-hidden="true" />
            <span>Close</span>
          </button>
        </div>

        <div
          style={{
            display: 'grid',
            gridTemplateColumns: 'repeat(auto-fit, minmax(300px, 1fr))',
            gap: 18,
          }}
        >
          {[
            { label: 'Sample A', s: left, v: lv, onChange: onChangeLeft, id: left.id },
            { label: 'Sample B', s: right, v: rv, onChange: onChangeRight, id: right.id },
          ].map((col) => (
            <div
              key={col.label}
              style={{
                padding: 16,
                borderRadius: 16,
                background: 'rgba(255,255,255,0.03)',
                border: '1px solid rgba(255,255,255,0.1)',
                display: 'flex',
                flexDirection: 'column',
                gap: 12,
              }}
            >
              <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', gap: 8 }}>
                <label className="mono muted" style={{ fontSize: 10.5 }} htmlFor={`cmp-${col.label}`}>
                  {col.label}
                </label>
                <span className={`verdict-chip verdict-${col.v.tone}`}>{col.v.verdictLabel}</span>
              </div>
              <select
                id={`cmp-${col.label}`}
                className="glass-select"
                value={col.id}
                onChange={(e) => col.onChange(e.target.value)}
              >
                {samples.map((opt) => (
                  <option key={opt.id} value={opt.id}>
                    [{opt.id}] {opt.title}
                  </option>
                ))}
              </select>

              <PreviewThumb sample={col.s} />

              <div>
                <div style={{ display: 'flex', justifyContent: 'space-between', marginBottom: 5 }}>
                  <span className="muted" style={{ fontSize: 12 }}>Synthetic Probability</span>
                  <span className="mono" style={{ fontWeight: 600 }}>
                    {Math.round(col.s.syntheticProbability * 100)}% ±{col.s.uncertaintyBand}%
                  </span>
                </div>
                <div className="glass-bar-track">
                  <div
                    className="glass-bar-fill"
                    style={{
                      width: `${col.s.syntheticProbability * 100}%`,
                      background:
                        col.v.tone === 'authentic'
                          ? '#2ce59b'
                          : col.v.tone === 'amber'
                            ? '#ffb347'
                            : '#ff3b6b',
                    }}
                  />
                </div>
              </div>

              <div style={{ display: 'flex', flexDirection: 'column', gap: 6 }}>
                {col.s.detectors.map((d) => (
                  <div key={d.id} style={{ display: 'flex', alignItems: 'center', gap: 8 }}>
                    <span style={{ fontSize: 11.5, color: '#9aa6ba', width: 115, flexShrink: 0 }}>
                      {d.shortName}
                    </span>
                    <div className="glass-bar-track" style={{ flex: 1 }}>
                      <div
                        className="glass-bar-fill"
                        style={{
                          width: `${d.score * 100}%`,
                          background: d.score >= 0.65 ? '#ff3b6b' : d.score >= 0.42 ? '#ffb347' : '#2ce59b',
                        }}
                      />
                    </div>
                    <span className="mono" style={{ fontSize: 11, width: 34, textAlign: 'right' }}>
                      {Math.round(d.score * 100)}%
                    </span>
                  </div>
                ))}
              </div>

              <div style={{ paddingTop: 8, borderTop: '1px solid rgba(255,255,255,0.08)' }}>
                <div className="mono muted" style={{ fontSize: 10, marginBottom: 6 }}>
                  KEY FINDINGS ({col.s.evidence.length})
                </div>
                <div style={{ display: 'flex', flexWrap: 'wrap', gap: 6 }}>
                  {col.s.evidence.map((ev) => (
                    <span
                      key={ev.id}
                      className={`verdict-chip ${
                        ev.severity === 'verified'
                          ? 'verdict-authentic'
                          : ev.severity === 'high'
                            ? 'verdict-crimson'
                            : 'verdict-amber'
                      }`}
                    >
                      {ev.title}
                    </span>
                  ))}
                </div>
              </div>
            </div>
          ))}
        </div>

        {/* Delta Summary Ribbon */}
        <div
          style={{
            marginTop: 16,
            padding: '12px 16px',
            borderRadius: 12,
            background: 'rgba(76, 232, 255, 0.08)',
            border: '1px solid rgba(76, 232, 255, 0.3)',
            display: 'flex',
            justifyContent: 'space-between',
            alignItems: 'center',
            flexWrap: 'wrap',
            gap: 10,
          }}
        >
          <span style={{ fontSize: 12.5 }}>
            <strong>Synthetic Risk Delta (B − A):</strong>{' '}
            <span className="mono" style={{ color: deltaPts >= 0 ? '#ff6b8f' : '#2ce59b' }}>
              {deltaPts >= 0 ? '+' : ''}
              {deltaPts} percentage points
            </span>
          </span>
          <span className="mono muted" style={{ fontSize: 11 }}>
            Active Threshold: {(threshold * 100).toFixed(0)}%
          </span>
        </div>
      </div>
    </dialog>
  );
};
