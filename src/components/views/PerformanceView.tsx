import React, { useState } from 'react';
import { SlidersHorizontal, ArrowUpRight, CheckCircle2, AlertTriangle, XCircle } from 'lucide-react';
import { BenchmarkMetrics, ForensicSample, OutcomeCategory } from '../../types/forensics';
import { classifySample } from '../../services/inferenceAdapter';
import { GlassCard } from '../GlassCard';
import { OutcomeFilter } from './SampleLabView';

interface PerformanceViewProps {
  samples: ForensicSample[];
  metrics: BenchmarkMetrics;
  threshold: number;
  onChangeThreshold: (value: number) => void;
  onJumpToSample: (id: string) => void;
  onFilterLabByOutcome: (outcome: OutcomeFilter) => void;
}

export const PerformanceView: React.FC<PerformanceViewProps> = ({
  samples,
  metrics,
  threshold,
  onChangeThreshold,
  onJumpToSample,
  onFilterLabByOutcome,
}) => {
  const [selectedCell, setSelectedCell] = useState<OutcomeCategory | null>(null);

  const cellSamples = selectedCell
    ? samples.filter((s) => classifySample(s, threshold).outcome === selectedCell)
    : [];

  // Operating point on ROC curve at current threshold
  const opX = metrics.fpr;
  const opY = metrics.recall;

  // Build ROC polyline points in 360x240 plot box
  const rw = 360;
  const rh = 240;
  const padL = 42;
  const padB = 34;
  const padT = 16;
  const padR = 16;
  const plotW = rw - padL - padR;
  const plotH = rh - padT - padB;

  const rocSorted = [...metrics.rocPoints].sort((a, b) =>
    a.fpr === b.fpr ? a.tpr - b.tpr : a.fpr - b.fpr
  );
  const rocPath = rocSorted
    .map((pt, i) => {
      const x = padL + pt.fpr * plotW;
      const y = padT + (1 - pt.tpr) * plotH;
      return `${i === 0 ? 'M' : 'L'} ${x.toFixed(1)} ${y.toFixed(1)}`;
    })
    .join(' ');
  const rocAreaPath = `${rocPath} L ${(padL + plotW).toFixed(1)} ${(padT + plotH).toFixed(1)} L ${padL} ${(padT + plotH).toFixed(1)} Z`;

  const opPx = padL + opX * plotW;
  const opPy = padT + (1 - opY) * plotH;

  const maxBin = Math.max(
    1,
    ...metrics.histogram.map((b) => Math.max(b.authenticCount, b.manipulatedCount))
  );

  // Borderline samples near threshold (+/- 15%)
  const borderline = samples.filter(
    (s) => Math.abs(s.syntheticProbability - threshold) <= 0.15
  );

  return (
    <div className="view-enter" style={{ display: 'flex', flexDirection: 'column', gap: 18 }}>
      <div>
        <h1 style={{ fontSize: 22, fontWeight: 700 }}>Model Performance &amp; Benchmarking</h1>
        <p className="muted" style={{ margin: '3px 0 0', fontSize: 12.5 }}>
          Adjust the Decision Threshold to inspect precision/recall trade-offs and flip borderline sample verdicts in real time
        </p>
      </div>

      {/* Live Threshold Calibration Console */}
      <GlassCard accent="cyan">
        <div style={{ padding: 20, display: 'flex', flexDirection: 'column', gap: 16 }}>
          <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', gap: 12, flexWrap: 'wrap' }}>
            <div style={{ display: 'flex', alignItems: 'center', gap: 10 }}>
              <SlidersHorizontal size={18} color="#4ce8ff" aria-hidden="true" />
              <div>
                <h2 style={{ fontSize: 16 }}>Live Decision Threshold Calibration</h2>
                <div className="muted" style={{ fontSize: 11.5 }}>
                  Samples with synthetic score ≥ {(threshold * 100).toFixed(0)}% are classified as Manipulated / Synthetic
                </div>
              </div>
            </div>
            <div style={{ display: 'flex', alignItems: 'center', gap: 8 }}>
              <span className="glass-pill mono" style={{ fontSize: 14, color: '#4ce8ff', padding: '6px 14px' }}>
                τ = {threshold.toFixed(2)} ({(threshold * 100).toFixed(0)}%)
              </span>
              <button type="button" className="glass-btn glass-btn-sm" onClick={() => onChangeThreshold(0.5)}>
                Reset 0.50
              </button>
            </div>
          </div>

          <div style={{ display: 'flex', alignItems: 'center', gap: 14 }}>
            <span className="mono muted" style={{ fontSize: 11, whiteSpace: 'nowrap' }}>Strict 0.15</span>
            <label htmlFor="decision-threshold-slider" className="visually-hidden">
              Decision Threshold
            </label>
            <input
              id="decision-threshold-slider"
              type="range"
              className="glass-slider"
              min={0.15}
              max={0.85}
              step={0.01}
              value={threshold}
              aria-valuetext={`${Math.round(threshold * 100)} percent synthetic cutoff`}
              style={
                {
                  '--attr-min': 0.15,
                  '--attr-max': 0.85,
                  '--control-value': threshold,
                } as React.CSSProperties
              }
              onChange={(e) => onChangeThreshold(Number(e.target.value))}
            />
            <span className="mono muted" style={{ fontSize: 11, whiteSpace: 'nowrap' }}>Lenient 0.85</span>
          </div>

          <div
            style={{
              display: 'grid',
              gridTemplateColumns: 'repeat(auto-fit, minmax(125px, 1fr))',
              gap: 10,
            }}
          >
            <MetricTile label="Precision" value={`${(metrics.precision * 100).toFixed(1)}%`} color="#2ce59b" />
            <MetricTile label="Recall (TPR)" value={`${(metrics.recall * 100).toFixed(1)}%`} color="#4ce8ff" />
            <MetricTile label="F1 Score" value={`${(metrics.f1 * 100).toFixed(1)}%`} color="#f2f5fa" />
            <MetricTile label="False Pos. Rate" value={`${(metrics.fpr * 100).toFixed(1)}%`} color="#ffb347" />
            <MetricTile label="Accuracy" value={`${(metrics.accuracy * 100).toFixed(1)}%`} color="#2ce59b" />
            <MetricTile label="ROC AUC" value={metrics.auc.toFixed(3)} color="#4ce8ff" />
          </div>

          {/* Borderline live flipping indicator */}
          {borderline.length > 0 && (
            <div style={{ display: 'flex', alignItems: 'center', gap: 8, flexWrap: 'wrap', paddingTop: 4 }}>
              <span className="mono muted" style={{ fontSize: 10.5 }}>NEAR CUTOFF:</span>
              {borderline.map((s) => {
                const v = classifySample(s, threshold);
                return (
                  <button
                    key={s.id}
                    type="button"
                    className="glass-btn glass-btn-sm"
                    onClick={() => onJumpToSample(s.id)}
                    style={{ fontSize: 11 }}
                  >
                    <span className="mono">{s.id}</span>
                    <span className="muted">({Math.round(s.syntheticProbability * 100)}%)</span>
                    <span
                      style={{
                        color:
                          v.outcome === 'TP' || v.outcome === 'TN'
                            ? '#2ce59b'
                            : v.outcome === 'FP'
                              ? '#ffb347'
                              : '#ff6b8f',
                        fontWeight: 600,
                      }}
                    >
                      → {v.outcome}
                    </span>
                  </button>
                );
              })}
            </div>
          )}
        </div>
      </GlassCard>

      {/* Top Charts Row: Confusion Matrix + ROC Curve */}
      <div className="perf-grid">
        {/* Clickable Confusion Matrix */}
        <GlassCard>
          <div style={{ padding: 20 }}>
            <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: 14 }}>
              <div>
                <h2 style={{ fontSize: 16 }}>Confusion Matrix</h2>
                <p className="muted" style={{ margin: '2px 0 0', fontSize: 11.5 }}>
                  Click any cell to inspect matching verification samples
                </p>
              </div>
              {selectedCell && (
                <button
                  type="button"
                  className="glass-btn glass-btn-sm"
                  onClick={() => setSelectedCell(null)}
                >
                  Clear
                </button>
              )}
            </div>

            <div style={{ display: 'grid', gridTemplateColumns: '64px 1fr 1fr', gap: 10, alignItems: 'stretch' }}>
              <div />
              <div className="mono muted" style={{ fontSize: 10.5, textAlign: 'center', paddingBottom: 4 }}>
                PRED: SYNTHETIC
              </div>
              <div className="mono muted" style={{ fontSize: 10.5, textAlign: 'center', paddingBottom: 4 }}>
                PRED: AUTHENTIC
              </div>

              <div className="mono muted" style={{ fontSize: 10.5, display: 'grid', placeItems: 'center', textAlign: 'center' }}>
                ACTUAL<br />FAKE
              </div>
              <MatrixCell
                code="TP"
                title="True Positive"
                count={metrics.tp}
                total={metrics.total}
                tone="authentic"
                selected={selectedCell === 'TP'}
                onClick={() => setSelectedCell(selectedCell === 'TP' ? null : 'TP')}
              />
              <MatrixCell
                code="FN"
                title="False Negative"
                count={metrics.fn}
                total={metrics.total}
                tone="crimson"
                selected={selectedCell === 'FN'}
                onClick={() => setSelectedCell(selectedCell === 'FN' ? null : 'FN')}
              />

              <div className="mono muted" style={{ fontSize: 10.5, display: 'grid', placeItems: 'center', textAlign: 'center' }}>
                ACTUAL<br />REAL
              </div>
              <MatrixCell
                code="FP"
                title="False Positive"
                count={metrics.fp}
                total={metrics.total}
                tone="amber"
                selected={selectedCell === 'FP'}
                onClick={() => setSelectedCell(selectedCell === 'FP' ? null : 'FP')}
              />
              <MatrixCell
                code="TN"
                title="True Negative"
                count={metrics.tn}
                total={metrics.total}
                tone="authentic"
                selected={selectedCell === 'TN'}
                onClick={() => setSelectedCell(selectedCell === 'TN' ? null : 'TN')}
              />
            </div>

            {selectedCell && (
              <div
                style={{
                  marginTop: 14,
                  padding: 12,
                  borderRadius: 12,
                  background: 'rgba(255,255,255,0.03)',
                  border: '1px solid rgba(255,255,255,0.1)',
                }}
              >
                <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: 8 }}>
                  <span className="mono" style={{ fontSize: 11.5, fontWeight: 600 }}>
                    {selectedCell} Cases ({cellSamples.length})
                  </span>
                  {(selectedCell === 'FP' || selectedCell === 'FN') && (
                    <button
                      type="button"
                      className="glass-btn glass-btn-sm"
                      onClick={() => onFilterLabByOutcome(selectedCell)}
                    >
                      Open in Lab
                    </button>
                  )}
                </div>
                {cellSamples.length === 0 ? (
                  <div className="muted" style={{ fontSize: 12 }}>Zero samples in this quadrant at τ = {threshold.toFixed(2)}.</div>
                ) : (
                  <div style={{ display: 'flex', flexDirection: 'column', gap: 6 }}>
                    {cellSamples.map((s) => (
                      <button
                        key={s.id}
                        type="button"
                        onClick={() => onJumpToSample(s.id)}
                        style={{
                          display: 'flex',
                          justifyContent: 'space-between',
                          alignItems: 'center',
                          padding: '7px 10px',
                          borderRadius: 8,
                          background: 'rgba(255,255,255,0.03)',
                          border: '1px solid rgba(255,255,255,0.07)',
                          color: '#f2f5fa',
                          cursor: 'pointer',
                          fontSize: 12,
                        }}
                      >
                        <span>
                          <span className="mono muted" style={{ marginRight: 8 }}>{s.id}</span>
                          {s.title}
                        </span>
                        <span className="mono" style={{ display: 'inline-flex', alignItems: 'center', gap: 4, color: '#4ce8ff' }}>
                          {Math.round(s.syntheticProbability * 100)}%
                          <ArrowUpRight size={12} aria-hidden="true" />
                        </span>
                      </button>
                    ))}
                  </div>
                )}
              </div>
            )}
          </div>
        </GlassCard>

        {/* ROC Curve & AUC Readout */}
        <GlassCard>
          <div style={{ padding: 20 }}>
            <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: 12 }}>
              <div>
                <h2 style={{ fontSize: 16 }}>ROC Curve &amp; Operating Point</h2>
                <p className="muted" style={{ margin: '2px 0 0', fontSize: 11.5 }}>
                  Cyan reticle tracks live threshold τ = {threshold.toFixed(2)}
                </p>
              </div>
              <span className="glass-pill mono" style={{ color: '#4ce8ff', borderColor: 'rgba(76,232,255,0.4)' }}>
                AUC {metrics.auc.toFixed(3)}
              </span>
            </div>

            <svg
              viewBox={`0 0 ${rw} ${rh}`}
              style={{ width: '100%', height: 'auto', display: 'block' }}
              role="img"
              aria-label={`ROC curve with AUC ${metrics.auc.toFixed(3)}, current operating point TPR ${(opY * 100).toFixed(0)} percent, FPR ${(opX * 100).toFixed(0)} percent`}
            >
              <defs>
                <linearGradient id="rocFill" x1="0" y1="0" x2="0" y2="1">
                  <stop offset="0%" stopColor="rgba(76,232,255,0.28)" />
                  <stop offset="100%" stopColor="rgba(76,232,255,0.0)" />
                </linearGradient>
              </defs>

              {/* Grid lines */}
              {[0, 0.25, 0.5, 0.75, 1].map((g) => (
                <g key={g}>
                  <line
                    x1={padL}
                    y1={padT + (1 - g) * plotH}
                    x2={padL + plotW}
                    y2={padT + (1 - g) * plotH}
                    stroke="rgba(255,255,255,0.07)"
                    strokeWidth="1"
                  />
                  <text
                    x={padL - 8}
                    y={padT + (1 - g) * plotH + 3}
                    fill="#738096"
                    fontSize="9.5"
                    textAnchor="end"
                    fontFamily="JetBrains Mono, monospace"
                  >
                    {(g * 100).toFixed(0)}
                  </text>
                  <text
                    x={padL + g * plotW}
                    y={padT + plotH + 15}
                    fill="#738096"
                    fontSize="9.5"
                    textAnchor="middle"
                    fontFamily="JetBrains Mono, monospace"
                  >
                    {(g * 100).toFixed(0)}
                  </text>
                </g>
              ))}

              {/* Diagonal random baseline */}
              <line
                x1={padL}
                y1={padT + plotH}
                x2={padL + plotW}
                y2={padT}
                stroke="rgba(255,255,255,0.22)"
                strokeWidth="1"
                strokeDasharray="4 4"
              />

              {/* Area + Curve */}
              <path d={rocAreaPath} fill="url(#rocFill)" />
              <path d={rocPath} fill="none" stroke="#4ce8ff" strokeWidth="2.4" strokeLinecap="round" strokeLinejoin="round" />

              {/* Operating point reticle */}
              <circle cx={opPx} cy={opPy} r={11} fill="rgba(76,232,255,0.2)" stroke="#4ce8ff" strokeWidth="1" />
              <circle cx={opPx} cy={opPy} r={4.5} fill="#f2f5fa" stroke="#4ce8ff" strokeWidth="2" />

              <text x={padL + plotW / 2} y={rh - 3} fill="#9aa6ba" fontSize="10" textAnchor="middle" fontFamily="JetBrains Mono, monospace">
                FALSE POSITIVE RATE (%)
              </text>
              <text
                x={12}
                y={padT + plotH / 2}
                fill="#9aa6ba"
                fontSize="10"
                textAnchor="middle"
                fontFamily="JetBrains Mono, monospace"
                transform={`rotate(-90 12 ${padT + plotH / 2})`}
              >
                TRUE POSITIVE RATE (%)
              </text>
            </svg>
          </div>
        </GlassCard>
      </div>

      {/* Bottom Charts Row: Confidence Histogram + Per-Modality Breakdown */}
      <div className="perf-grid">
        {/* Confidence Score Distribution Histogram */}
        <GlassCard>
          <div style={{ padding: 20 }}>
            <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: 14, flexWrap: 'wrap', gap: 8 }}>
              <div>
                <h2 style={{ fontSize: 16 }}>Confidence Score Distribution</h2>
                <p className="muted" style={{ margin: '2px 0 0', fontSize: 11.5 }}>
                  Separation between Authentic (mint) and Manipulated (crimson)
                </p>
              </div>
              <div style={{ display: 'flex', gap: 10, fontSize: 11 }}>
                <span style={{ display: 'inline-flex', alignItems: 'center', gap: 5, color: '#2ce59b' }}>
                  <span style={{ width: 8, height: 8, borderRadius: 2, background: '#2ce59b' }} /> Authentic
                </span>
                <span style={{ display: 'inline-flex', alignItems: 'center', gap: 5, color: '#ff6b8f' }}>
                  <span style={{ width: 8, height: 8, borderRadius: 2, background: '#ff3b6b' }} /> Synthetic
                </span>
              </div>
            </div>

            <div style={{ position: 'relative', height: 170, display: 'flex', alignItems: 'flex-end', gap: 6, padding: '16px 4px 24px' }}>
              {/* Threshold marker line */}
              <div
                aria-hidden="true"
                style={{
                  position: 'absolute',
                  top: 0,
                  bottom: 20,
                  left: `${threshold * 100}%`,
                  width: 2,
                  background: '#4ce8ff',
                  boxShadow: '0 0 10px rgba(76,232,255,0.8)',
                  zIndex: 5,
                }}
              >
                <span
                  className="mono"
                  style={{
                    position: 'absolute',
                    top: -2,
                    left: 5,
                    fontSize: 9.5,
                    color: '#4ce8ff',
                    whiteSpace: 'nowrap',
                  }}
                >
                  τ={(threshold * 100).toFixed(0)}%
                </span>
              </div>

              {metrics.histogram.map((bin) => (
                <div
                  key={bin.binLabel}
                  style={{
                    flex: 1,
                    height: '100%',
                    display: 'flex',
                    flexDirection: 'column',
                    justifyContent: 'flex-end',
                    alignItems: 'center',
                    gap: 4,
                    position: 'relative',
                  }}
                >
                  <div style={{ display: 'flex', alignItems: 'flex-end', gap: 2, width: '100%', height: '100%' }}>
                    <div
                      title={`Authentic ${bin.binLabel}-${Number(bin.binLabel) + 10}%: ${bin.authenticCount}`}
                      style={{
                        flex: 1,
                        height: `${(bin.authenticCount / maxBin) * 100}%`,
                        minHeight: bin.authenticCount > 0 ? 6 : 0,
                        borderRadius: '4px 4px 0 0',
                        background: 'linear-gradient(180deg, #2ce59b, rgba(44,229,155,0.45))',
                        transition: 'height 300ms ease',
                      }}
                    />
                    <div
                      title={`Manipulated ${bin.binLabel}-${Number(bin.binLabel) + 10}%: ${bin.manipulatedCount}`}
                      style={{
                        flex: 1,
                        height: `${(bin.manipulatedCount / maxBin) * 100}%`,
                        minHeight: bin.manipulatedCount > 0 ? 6 : 0,
                        borderRadius: '4px 4px 0 0',
                        background: 'linear-gradient(180deg, #ff3b6b, rgba(255,59,107,0.45))',
                        transition: 'height 300ms ease',
                      }}
                    />
                  </div>
                  <span
                    className="mono muted-dim"
                    style={{ position: 'absolute', bottom: -20, fontSize: 9.5 }}
                  >
                    {bin.binLabel}
                  </span>
                </div>
              ))}
            </div>
          </div>
        </GlassCard>

        {/* Per-Modality Accuracy Breakdown */}
        <GlassCard>
          <div style={{ padding: 20 }}>
            <h2 style={{ fontSize: 16, marginBottom: 4 }}>Per-Modality Accuracy Breakdown</h2>
            <p className="muted" style={{ margin: '0 0 14px', fontSize: 11.5 }}>
              Dynamically recomputed at τ = {threshold.toFixed(2)} across active suite
            </p>

            <div className="table-scroll">
              <table className="forensic-table">
                <caption className="visually-hidden">Accuracy breakdown by media modality</caption>
                <thead>
                  <tr>
                    <th scope="col">Modality</th>
                    <th scope="col">Correct / N</th>
                    <th scope="col">Accuracy</th>
                    <th scope="col">Mean Conf.</th>
                    <th scope="col" style={{ textAlign: 'right' }}>Latency</th>
                  </tr>
                </thead>
                <tbody>
                  {metrics.perModality.map((m) => (
                    <tr key={m.modality}>
                      <td style={{ textTransform: 'capitalize', fontWeight: 600 }}>{m.modality}</td>
                      <td className="mono">{m.correct} / {m.total}</td>
                      <td style={{ minWidth: 130 }}>
                        <div style={{ display: 'flex', alignItems: 'center', gap: 8 }}>
                          <div className="glass-bar-track" style={{ height: 6, flex: 1 }}>
                            <div
                              className="glass-bar-fill"
                              style={{
                                width: `${m.accuracy * 100}%`,
                                background: m.accuracy >= 0.8 ? '#2ce59b' : '#ffb347',
                              }}
                            />
                          </div>
                          <span className="mono" style={{ fontSize: 11.5, width: 38, textAlign: 'right' }}>
                            {(m.accuracy * 100).toFixed(0)}%
                          </span>
                        </div>
                      </td>
                      <td className="mono">{(m.meanConfidence * 100).toFixed(0)}%</td>
                      <td className="mono muted" style={{ textAlign: 'right' }}>{m.avgLatencyMs} ms</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
        </GlassCard>
      </div>
    </div>
  );
};

const MetricTile: React.FC<{ label: string; value: string; color: string }> = ({
  label,
  value,
  color,
}) => (
  <div
    style={{
      padding: '10px 12px',
      borderRadius: 12,
      background: 'rgba(255,255,255,0.035)',
      border: '1px solid rgba(255,255,255,0.09)',
    }}
  >
    <div className="mono muted" style={{ fontSize: 9.5, textTransform: 'uppercase' }}>{label}</div>
    <div className="mono" style={{ fontSize: 18, fontWeight: 600, color, marginTop: 2 }}>{value}</div>
  </div>
);

const MatrixCell: React.FC<{
  code: OutcomeCategory;
  title: string;
  count: number;
  total: number;
  tone: 'authentic' | 'amber' | 'crimson';
  selected: boolean;
  onClick: () => void;
}> = ({ code, title, count, total, tone, selected, onClick }) => {
  const color = tone === 'authentic' ? '#2ce59b' : tone === 'amber' ? '#ffb347' : '#ff6b8f';
  const bg =
    tone === 'authentic'
      ? 'rgba(44,229,155,0.12)'
      : tone === 'amber'
        ? 'rgba(255,179,71,0.12)'
        : 'rgba(255,59,107,0.12)';
  const Icon = tone === 'authentic' ? CheckCircle2 : tone === 'amber' ? AlertTriangle : XCircle;

  return (
    <button
      type="button"
      onClick={onClick}
      aria-pressed={selected}
      style={{
        padding: '18px 14px',
        borderRadius: 14,
        background: selected ? bg : 'rgba(255,255,255,0.03)',
        border: selected ? `2px solid ${color}` : `1px solid ${color}55`,
        color: '#f2f5fa',
        cursor: 'pointer',
        display: 'flex',
        flexDirection: 'column',
        alignItems: 'center',
        justifyContent: 'center',
        gap: 4,
        transition: 'background 160ms ease, border-color 160ms ease',
      }}
    >
      <span style={{ display: 'inline-flex', alignItems: 'center', gap: 5, fontSize: 11, color, fontFamily: 'var(--font-mono)' }}>
        <Icon size={13} aria-hidden="true" />
        {code} · {title}
      </span>
      <span className="mono" style={{ fontSize: 30, fontWeight: 700, lineHeight: 1.1 }}>
        {count}
      </span>
      <span className="mono muted" style={{ fontSize: 10.5 }}>
        {total > 0 ? `${Math.round((count / total) * 100)}% of suite` : '0%'}
      </span>
    </button>
  );
};
