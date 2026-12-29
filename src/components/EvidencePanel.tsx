import React, { useState } from 'react';
import {
  ChevronDown,
  ChevronUp,
  RefreshCw,
  Columns2,
  BookmarkPlus,
  FileText,
  ShieldCheck,
  AlertTriangle,
  ShieldAlert,
  Crosshair,
} from 'lucide-react';
import { EvidenceItem, ForensicSample } from '../types/forensics';
import { classifySample } from '../services/inferenceAdapter';
import { GlassCard } from './GlassCard';
import { ConfidenceGauge } from './ConfidenceGauge';

interface EvidencePanelProps {
  sample: ForensicSample;
  threshold: number;
  highlightedEvidence: EvidenceItem | null;
  onSelectEvidence: (item: EvidenceItem) => void;
  onRescan: () => void;
  onCompare: () => void;
  onAddToSuite: () => void;
  onOpenReport: () => void;
  alreadyInSuite: boolean;
  scanning: boolean;
}

export const EvidencePanel: React.FC<EvidencePanelProps> = ({
  sample,
  threshold,
  highlightedEvidence,
  onSelectEvidence,
  onRescan,
  onCompare,
  onAddToSuite,
  onOpenReport,
  alreadyInSuite,
  scanning,
}) => {
  const [expandedDetector, setExpandedDetector] = useState<string | null>(sample.detectors[0]?.id ?? null);
  const verdict = classifySample(sample, threshold);

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: 14 }}>
      {/* Hero Confidence Gauge Card */}
      <GlassCard accent={verdict.tone} innerClassName="panel-pad">
        <div style={{ padding: 20 }}>
          <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: 8 }}>
            <span className="mono muted" style={{ fontSize: 10.5, letterSpacing: '0.07em' }}>
              {sample.metadata.caseId}
            </span>
            <span
              className="mono"
              style={{
                fontSize: 10.5,
                color:
                  verdict.riskLevel === 'CRITICAL'
                    ? '#ff6b8f'
                    : verdict.riskLevel === 'HIGH'
                      ? '#ff6b8f'
                      : verdict.riskLevel === 'ELEVATED'
                        ? '#ffb347'
                        : '#2ce59b',
              }}
            >
              RISK: {verdict.riskLevel}
            </span>
          </div>

          <ConfidenceGauge
            syntheticProb={sample.syntheticProbability}
            uncertaintyBand={sample.uncertaintyBand}
            confidenceDisplay={verdict.confidenceDisplay}
            verdictLabel={verdict.verdictLabel}
            tone={verdict.tone}
            threshold={threshold}
          />

          <div
            style={{
              display: 'grid',
              gridTemplateColumns: '1fr 1fr 1fr',
              gap: 8,
              marginTop: 16,
              paddingTop: 14,
              borderTop: '1px solid rgba(255,255,255,0.08)',
              textAlign: 'center',
            }}
          >
            <div>
              <div className="mono muted" style={{ fontSize: 9.5 }}>LATENCY</div>
              <div className="mono" style={{ fontSize: 13, fontWeight: 600 }}>{sample.latencyMs} ms</div>
            </div>
            <div>
              <div className="mono muted" style={{ fontSize: 9.5 }}>C2PA</div>
              <div
                className="mono"
                style={{
                  fontSize: 13,
                  fontWeight: 600,
                  color:
                    sample.metadata.c2paStatus === 'verified'
                      ? '#2ce59b'
                      : sample.metadata.c2paStatus === 'invalid'
                        ? '#ff6b8f'
                        : '#ffb347',
                }}
              >
                {sample.metadata.c2paStatus.toUpperCase()}
              </div>
            </div>
            <div>
              <div className="mono muted" style={{ fontSize: 9.5 }}>DETECTORS</div>
              <div className="mono" style={{ fontSize: 13, fontWeight: 600 }}>{sample.detectors.length}</div>
            </div>
          </div>
        </div>
      </GlassCard>

      {/* Action Bar */}
      <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: 8 }}>
        <button type="button" className="glass-btn glass-btn-sm" disabled={scanning} onClick={onRescan}>
          <RefreshCw size={13} aria-hidden="true" />
          <span>Re-scan</span>
        </button>
        <button type="button" className="glass-btn glass-btn-sm" onClick={onCompare}>
          <Columns2 size={13} aria-hidden="true" />
          <span>Compare</span>
        </button>
        <button
          type="button"
          className="glass-btn glass-btn-sm"
          disabled={alreadyInSuite}
          onClick={onAddToSuite}
        >
          <BookmarkPlus size={13} aria-hidden="true" />
          <span>{alreadyInSuite ? 'In Test Suite' : 'Add to Suite'}</span>
        </button>
        <button type="button" className="glass-btn glass-btn-primary glass-btn-sm" onClick={onOpenReport}>
          <FileText size={13} aria-hidden="true" />
          <span>Report</span>
        </button>
      </div>

      {/* Expandable Model Ensemble Breakdown */}
      <GlassCard>
        <div style={{ padding: 16 }}>
          <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: 12 }}>
            <h3 style={{ fontSize: 14, fontWeight: 600 }}>Model Ensemble Breakdown</h3>
            <span className="mono muted" style={{ fontSize: 10.5 }}>Weighted Fusion</span>
          </div>
          <div style={{ display: 'flex', flexDirection: 'column', gap: 9 }}>
            {sample.detectors.map((d) => {
              const pct = Math.round(d.score * 100);
              const color =
                d.score >= 0.68 ? '#ff3b6b' : d.score >= 0.42 ? '#ffb347' : '#2ce59b';
              const isOpen = expandedDetector === d.id;
              return (
                <div
                  key={d.id}
                  style={{
                    borderRadius: 12,
                    background: 'rgba(255,255,255,0.03)',
                    border: '1px solid rgba(255,255,255,0.07)',
                    overflow: 'hidden',
                  }}
                >
                  <button
                    type="button"
                    aria-expanded={isOpen}
                    onClick={() => setExpandedDetector(isOpen ? null : d.id)}
                    style={{
                      width: '100%',
                      display: 'flex',
                      flexDirection: 'column',
                      gap: 7,
                      padding: '10px 12px',
                      background: 'transparent',
                      border: 0,
                      color: 'inherit',
                      cursor: 'pointer',
                      textAlign: 'left',
                    }}
                  >
                    <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', width: '100%', gap: 8 }}>
                      <span style={{ fontSize: 12.5, fontWeight: 500 }}>{d.name}</span>
                      <span style={{ display: 'inline-flex', alignItems: 'center', gap: 6 }}>
                        <span className="mono muted" style={{ fontSize: 10 }}>
                          w={Math.round(d.weight * 100)}%
                        </span>
                        <span className="mono" style={{ fontSize: 12, fontWeight: 600, color }}>
                          {pct}%
                        </span>
                        {isOpen ? <ChevronUp size={13} aria-hidden="true" /> : <ChevronDown size={13} aria-hidden="true" />}
                      </span>
                    </div>
                    <div className="glass-bar-track">
                      <div
                        className="glass-bar-fill"
                        style={{
                          width: `${pct}%`,
                          background: `linear-gradient(90deg, ${color}88, ${color})`,
                        }}
                      />
                    </div>
                  </button>
                  {isOpen && (
                    <div
                      style={{
                        padding: '0 12px 10px',
                        fontSize: 11.5,
                        color: '#9aa6ba',
                        borderTop: '1px solid rgba(255,255,255,0.06)',
                        paddingTop: 8,
                      }}
                    >
                      <div style={{ color: '#e2e8f0', marginBottom: 4 }}>{d.finding}</div>
                      <div style={{ fontSize: 11 }}>{d.description}</div>
                      <div className="mono muted-dim" style={{ fontSize: 10, marginTop: 4 }}>
                        Latency: {d.latencyMs} ms
                      </div>
                    </div>
                  )}
                </div>
              );
            })}
          </div>
        </div>
      </GlassCard>

      {/* Explainable AI Evidence Cards */}
      <GlassCard>
        <div style={{ padding: 16 }}>
          <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: 10 }}>
            <h3 style={{ fontSize: 14, fontWeight: 600 }}>Explainable Evidence</h3>
            <span className="mono muted" style={{ fontSize: 10.5 }}>Click to locate</span>
          </div>
          <div style={{ display: 'flex', flexDirection: 'column', gap: 9 }}>
            {sample.evidence.map((ev) => {
              const selected = highlightedEvidence?.id === ev.id;
              const SevIcon =
                ev.severity === 'verified'
                  ? ShieldCheck
                  : ev.severity === 'high'
                    ? ShieldAlert
                    : AlertTriangle;
              const accent =
                ev.severity === 'verified'
                  ? '#2ce59b'
                  : ev.severity === 'high'
                    ? '#ff3b6b'
                    : '#ffb347';

              return (
                <button
                  key={ev.id}
                  type="button"
                  onClick={() => onSelectEvidence(ev)}
                  style={{
                    width: '100%',
                    textAlign: 'left',
                    padding: '11px 12px',
                    borderRadius: 12,
                    background: selected ? 'rgba(76,232,255,0.12)' : 'rgba(255,255,255,0.03)',
                    border: selected
                      ? '1px solid rgba(76,232,255,0.5)'
                      : '1px solid rgba(255,255,255,0.08)',
                    color: 'inherit',
                    cursor: 'pointer',
                    transition: 'border-color 160ms ease, background 160ms ease',
                  }}
                >
                  <div style={{ display: 'flex', alignItems: 'flex-start', justifyContent: 'space-between', gap: 8 }}>
                    <div style={{ display: 'flex', alignItems: 'center', gap: 7 }}>
                      <SevIcon size={14} color={accent} aria-hidden="true" />
                      <span style={{ fontSize: 12.5, fontWeight: 600, color: '#f2f5fa' }}>{ev.title}</span>
                    </div>
                    <span className="mono" style={{ fontSize: 10.5, color: accent, flexShrink: 0 }}>
                      {ev.confidence}%
                    </span>
                  </div>
                  <p style={{ margin: '5px 0 4px', fontSize: 11.8, color: '#aeb9cc', lineHeight: 1.45 }}>
                    {ev.summary}
                  </p>
                  <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', gap: 8, marginTop: 4 }}>
                    <span className="mono muted-dim" style={{ fontSize: 10 }}>{ev.technicalNote}</span>
                    {(ev.region || ev.layerHint) && (
                      <span style={{ display: 'inline-flex', alignItems: 'center', gap: 3, fontSize: 10, color: '#4ce8ff', flexShrink: 0 }}>
                        <Crosshair size={11} aria-hidden="true" />
                        Locate
                      </span>
                    )}
                  </div>
                </button>
              );
            })}
          </div>
        </div>
      </GlassCard>
    </div>
  );
};
