import React, { useEffect, useRef, useState } from 'react';
import {
  Play,
  Image as ImageIcon,
  Mic,
  Video,
  FileText,
  Columns2,
  ArrowUpRight,
  CheckCircle2,
  AlertTriangle,
  XCircle,
  Loader2,
  Database,
} from 'lucide-react';
import { BenchmarkMetrics, DatasetInfo, ForensicSample, GroundTruth, Modality } from '../../types/forensics';
import { classifySample } from '../../services/inferenceAdapter';
import { renderPortraitLayer } from '../../utils/visualGenerators';
import { GlassCard } from '../GlassCard';

export type OutcomeFilter = 'all' | 'correct' | 'FP' | 'FN';

interface SampleLabViewProps {
  samples: ForensicSample[];
  datasets: DatasetInfo[];
  metrics: BenchmarkMetrics;
  threshold: number;
  outcomeFilterInitial?: OutcomeFilter;
  batchRunning: boolean;
  batchProgressMap: Record<string, 'pending' | 'scanning' | 'done'>;
  onRunBatch: (targetIds: string[]) => void;
  onOpenSample: (id: string) => void;
  onCompareSamples: (leftId: string, rightId: string) => void;
}

const CardPreview: React.FC<{ sample: ForensicSample }> = ({ sample }) => {
  const ref = useRef<HTMLCanvasElement>(null);
  useEffect(() => {
    if (ref.current) {
      renderPortraitLayer(ref.current, sample, 'original', { width: 320, height: 170 });
    }
  }, [sample]);

  if (sample.isUserUpload && sample.objectUrl && sample.modality === 'image') {
    return (
      <img
        src={sample.objectUrl}
        alt={sample.title}
        style={{ width: '100%', height: 128, objectFit: 'cover', display: 'block' }}
      />
    );
  }
  return (
    <canvas
      ref={ref}
      style={{ width: '100%', height: 128, objectFit: 'cover', display: 'block' }}
      aria-label={`Preview of ${sample.title}`}
    />
  );
};

export const SampleLabView: React.FC<SampleLabViewProps> = ({
  samples,
  datasets,
  metrics,
  threshold,
  outcomeFilterInitial = 'all',
  batchRunning,
  batchProgressMap,
  onRunBatch,
  onOpenSample,
  onCompareSamples,
}) => {
  const [modFilter, setModFilter] = useState<'all' | Modality>('all');
  const [truthFilter, setTruthFilter] = useState<'all' | GroundTruth>('all');
  const [outcomeFilter, setOutcomeFilter] = useState<OutcomeFilter>(outcomeFilterInitial);
  const [comparePick, setComparePick] = useState<string[]>([]);

  useEffect(() => {
    setOutcomeFilter(outcomeFilterInitial);
  }, [outcomeFilterInitial]);

  const filtered = samples.filter((s) => {
    if (modFilter !== 'all' && s.modality !== modFilter) return false;
    if (truthFilter !== 'all' && s.groundTruth !== truthFilter) return false;
    const outcome = classifySample(s, threshold).outcome;
    if (outcomeFilter === 'correct' && outcome !== 'TP' && outcome !== 'TN') return false;
    if (outcomeFilter === 'FP' && outcome !== 'FP') return false;
    if (outcomeFilter === 'FN' && outcome !== 'FN') return false;
    return true;
  });

  const toggleComparePick = (id: string) => {
    setComparePick((prev) => {
      if (prev.includes(id)) return prev.filter((x) => x !== id);
      if (prev.length >= 2) return [prev[1], id];
      return [...prev, id];
    });
  };

  return (
    <div className="view-enter" style={{ display: 'flex', flexDirection: 'column', gap: 18 }}>
      {/* Header + Batch Run Controls */}
      <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'flex-end', gap: 14, flexWrap: 'wrap' }}>
        <div>
          <h1 style={{ fontSize: 22, fontWeight: 700 }}>Sample Lab &amp; Batch Testing Suite</h1>
          <p className="muted" style={{ margin: '3px 0 0', fontSize: 12.5 }}>
            {samples.length} curated authentic, synthetic, and compression edge-case specimens across 3 modalities
          </p>
        </div>

        <div style={{ display: 'flex', gap: 8, flexWrap: 'wrap' }}>
          {comparePick.length === 2 && (
            <button
              type="button"
              className="glass-btn"
              onClick={() => onCompareSamples(comparePick[0], comparePick[1])}
            >
              <Columns2 size={14} aria-hidden="true" />
              <span>Compare ({comparePick[0]} vs {comparePick[1]})</span>
            </button>
          )}
          <button
            type="button"
            className="glass-btn glass-btn-primary"
            disabled={batchRunning || filtered.length === 0}
            onClick={() => onRunBatch(filtered.map((s) => s.id))}
          >
            {batchRunning ? (
              <Loader2 size={14} aria-hidden="true" />
            ) : (
              <Play size={14} aria-hidden="true" />
            )}
            <span>{batchRunning ? 'Evaluating Batch…' : `Run Batch Evaluation (${filtered.length})`}</span>
          </button>
        </div>
      </div>

      {/* Live Benchmark Summary Strip */}
      <GlassCard>
        <div
          style={{
            padding: '14px 18px',
            display: 'grid',
            gridTemplateColumns: 'repeat(auto-fit, minmax(120px, 1fr))',
            gap: 14,
            alignItems: 'center',
          }}
        >
          <StatMini label="Accuracy" value={`${(metrics.accuracy * 100).toFixed(1)}%`} color="#4ce8ff" />
          <StatMini label="Precision" value={`${(metrics.precision * 100).toFixed(1)}%`} color="#2ce59b" />
          <StatMini label="Recall" value={`${(metrics.recall * 100).toFixed(1)}%`} color="#2ce59b" />
          <StatMini label="F1 Score" value={`${(metrics.f1 * 100).toFixed(1)}%`} color="#f2f5fa" />
          <StatMini label="False Positives" value={String(metrics.fp)} color="#ffb347" />
          <StatMini label="False Negatives" value={String(metrics.fn)} color="#ff6b8f" />
          <StatMini label="Cutoff" value={`${(threshold * 100).toFixed(0)}%`} color="#9aa6ba" />
        </div>
      </GlassCard>

      {/* Filter Chips Row */}
      <div style={{ display: 'flex', flexWrap: 'wrap', gap: 12, alignItems: 'center' }}>
        <ChipGroup
          label="Modality"
          options={[
            { id: 'all', text: 'All' },
            { id: 'image', text: 'Image' },
            { id: 'audio', text: 'Audio' },
            { id: 'video', text: 'Video' },
            { id: 'text', text: 'Text' },
          ]}
          value={modFilter}
          onChange={(v) => setModFilter(v as 'all' | Modality)}
        />
        <ChipGroup
          label="Truth"
          options={[
            { id: 'all', text: 'All' },
            { id: 'authentic', text: 'Authentic' },
            { id: 'manipulated', text: 'Manipulated' },
          ]}
          value={truthFilter}
          onChange={(v) => setTruthFilter(v as 'all' | GroundTruth)}
        />
        <ChipGroup
          label="Outcome"
          options={[
            { id: 'all', text: 'All' },
            { id: 'correct', text: 'Correct' },
            { id: 'FP', text: 'False Positive' },
            { id: 'FN', text: 'False Negative' },
          ]}
          value={outcomeFilter}
          onChange={(v) => setOutcomeFilter(v as OutcomeFilter)}
        />
      </div>

      {/* Sample Cards Grid */}
      {filtered.length === 0 ? (
        <GlassCard>
          <div style={{ padding: 36, textAlign: 'center' }}>
            <div style={{ fontSize: 15, fontWeight: 600 }}>No samples match the active filters</div>
            <p className="muted" style={{ fontSize: 12.5 }}>
              Try resetting Outcome or Truth filters, or adjust the decision threshold in Model Performance.
            </p>
            <button
              type="button"
              className="glass-btn glass-btn-sm"
              onClick={() => {
                setModFilter('all');
                setTruthFilter('all');
                setOutcomeFilter('all');
              }}
            >
              Reset Filters
            </button>
          </div>
        </GlassCard>
      ) : (
        <div className="lab-grid">
          {filtered.map((s) => {
            const v = classifySample(s, threshold);
            const batchState = batchProgressMap[s.id];
            const picked = comparePick.includes(s.id);
            const isCorrect = v.outcome === 'TP' || v.outcome === 'TN';
            const ModIcon =
              s.modality === 'image'
                ? ImageIcon
                : s.modality === 'audio'
                  ? Mic
                  : s.modality === 'text'
                    ? FileText
                    : Video;

            return (
              <GlassCard
                key={s.id}
                accent={batchState === 'scanning' ? 'cyan' : picked ? 'cyan' : v.tone}
              >
                <div style={{ display: 'flex', flexDirection: 'column', height: '100%' }}>
                  <div style={{ position: 'relative', overflow: 'hidden' }}>
                    <CardPreview sample={s} />
                    <div
                      style={{
                        position: 'absolute',
                        top: 8,
                        left: 8,
                        right: 8,
                        display: 'flex',
                        justifyContent: 'space-between',
                        gap: 6,
                      }}
                    >
                      <span className="glass-pill mono" style={{ background: 'rgba(5,8,14,0.8)', fontSize: 10 }}>
                        <ModIcon size={10} aria-hidden="true" />
                        {s.id}
                      </span>
                      <span
                        className="glass-pill mono"
                        style={{
                          background: 'rgba(5,8,14,0.82)',
                          fontSize: 10,
                          color: isCorrect ? '#2ce59b' : v.outcome === 'FP' ? '#ffb347' : '#ff6b8f',
                        }}
                      >
                        {isCorrect ? (
                          <CheckCircle2 size={11} aria-hidden="true" />
                        ) : v.outcome === 'FP' ? (
                          <AlertTriangle size={11} aria-hidden="true" />
                        ) : (
                          <XCircle size={11} aria-hidden="true" />
                        )}
                        {v.outcome}
                      </span>
                    </div>
                    {batchState === 'scanning' && (
                      <div
                        style={{
                          position: 'absolute',
                          inset: 0,
                          display: 'grid',
                          placeItems: 'center',
                          background: 'rgba(4,7,13,0.68)',
                          color: '#4ce8ff',
                          fontFamily: 'var(--font-mono)',
                          fontSize: 11,
                        }}
                      >
                        <div style={{ display: 'flex', alignItems: 'center', gap: 6 }}>
                          <Loader2 size={14} aria-hidden="true" />
                          <span>SCANNING…</span>
                        </div>
                      </div>
                    )}
                  </div>

                  <div style={{ padding: 14, display: 'flex', flexDirection: 'column', gap: 9, flex: 1 }}>
                    <div>
                      <div style={{ fontWeight: 600, fontSize: 13.5, lineHeight: 1.3 }}>{s.title}</div>
                      <div className="muted" style={{ fontSize: 11.5, marginTop: 2 }}>{s.subtitle}</div>
                    </div>

                    <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', gap: 6, flexWrap: 'wrap' }}>
                      <span className={`verdict-chip verdict-${v.tone}`} style={{ fontSize: 10.5 }}>
                        {v.verdictLabel}
                      </span>
                      <span className="mono muted" style={{ fontSize: 10.5 }}>
                        Truth: <strong style={{ color: '#e2e8f0' }}>{s.groundTruth}</strong>
                      </span>
                    </div>

                    <div>
                      <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: 11, marginBottom: 4 }}>
                        <span className="muted">Synthetic Risk</span>
                        <span className="mono" style={{ fontWeight: 600 }}>
                          {Math.round(s.syntheticProbability * 100)}% (±{s.uncertaintyBand}%)
                        </span>
                      </div>
                      <div className="glass-bar-track" style={{ height: 6 }}>
                        <div
                          className="glass-bar-fill"
                          style={{
                            width: `${s.syntheticProbability * 100}%`,
                            background:
                              s.syntheticProbability >= threshold ? '#ff3b6b' : '#2ce59b',
                          }}
                        />
                      </div>
                    </div>

                    {s.edgeCaseNote && (
                      <div
                        style={{
                          padding: '6px 9px',
                          borderRadius: 8,
                          background: 'rgba(255,179,71,0.1)',
                          border: '1px solid rgba(255,179,71,0.28)',
                          fontSize: 10.5,
                          color: '#ffd089',
                        }}
                      >
                        {s.edgeCaseNote}
                      </div>
                    )}

                    <div style={{ display: 'flex', gap: 7, marginTop: 'auto', paddingTop: 4 }}>
                      <button
                        type="button"
                        className="glass-btn glass-btn-sm"
                        style={{ flex: 1 }}
                        onClick={() => onOpenSample(s.id)}
                      >
                        <span>Inspect</span>
                        <ArrowUpRight size={12} aria-hidden="true" />
                      </button>
                      <button
                        type="button"
                        className={`glass-btn glass-btn-sm ${picked ? 'glass-btn-active' : ''}`}
                        aria-pressed={picked}
                        onClick={() => toggleComparePick(s.id)}
                      >
                        <Columns2 size={12} aria-hidden="true" />
                        <span>{picked ? 'Picked' : 'Select'}</span>
                      </button>
                    </div>
                  </div>
                </div>
              </GlassCard>
            );
          })}
        </div>
      )}

      {/* Integrated Open-Source Benchmark Datasets Hub */}
      <GlassCard accent="cyan">
        <div style={{ padding: 20 }}>
          <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: 14, flexWrap: 'wrap', gap: 10 }}>
            <div style={{ display: 'flex', alignItems: 'center', gap: 9 }}>
              <Database size={17} color="#4ce8ff" aria-hidden="true" />
              <div>
                <h2 style={{ fontSize: 17 }}>Integrated Benchmark Datasets &amp; Paired Models</h2>
                <p className="muted" style={{ margin: '2px 0 0', fontSize: 12 }}>
                  Public research corpora powering VERITAS Labs pretrained detectors &amp; calibration suites
                </p>
              </div>
            </div>
            <span className="glass-pill mono" style={{ color: '#4ce8ff' }}>{datasets.length} DATASETS</span>
          </div>

          <div className="table-scroll">
            <table className="forensic-table">
              <caption className="visually-hidden">Integrated open-source deepfake detection benchmark datasets</caption>
              <thead>
                <tr>
                  <th scope="col">Dataset</th>
                  <th scope="col">Modality</th>
                  <th scope="col">Scale</th>
                  <th scope="col">Paired Model / HuggingFace Repo</th>
                  <th scope="col" style={{ textAlign: 'right' }}>Ref. F1</th>
                </tr>
              </thead>
              <tbody>
                {datasets.map((ds) => (
                  <tr key={ds.id}>
                    <td>
                      <div style={{ fontWeight: 600 }}>{ds.name}</div>
                      <div className="muted-dim" style={{ fontSize: 11 }}>{ds.description}</div>
                    </td>
                    <td>
                      <span className="glass-pill mono" style={{ textTransform: 'uppercase', fontSize: 10 }}>
                        {ds.modality}
                      </span>
                    </td>
                    <td className="mono" style={{ fontSize: 11.5 }}>{ds.samplesCount}</td>
                    <td>
                      <div style={{ fontSize: 12 }}>{ds.modelPaired}</div>
                      <div className="mono muted-dim" style={{ fontSize: 10.5 }}>{ds.huggingfaceId}</div>
                    </td>
                    <td className="mono" style={{ textAlign: 'right', color: '#2ce59b', fontWeight: 600 }}>
                      {ds.f1Reported}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      </GlassCard>
    </div>
  );
};

const StatMini: React.FC<{ label: string; value: string; color: string }> = ({
  label,
  value,
  color,
}) => (
  <div>
    <div className="mono muted" style={{ fontSize: 10, textTransform: 'uppercase', letterSpacing: '0.06em' }}>
      {label}
    </div>
    <div className="mono" style={{ fontSize: 20, fontWeight: 600, color, marginTop: 2 }}>
      {value}
    </div>
  </div>
);

const ChipGroup: React.FC<{
  label: string;
  options: Array<{ id: string; text: string }>;
  value: string;
  onChange: (id: string) => void;
}> = ({ label, options, value, onChange }) => (
  <div style={{ display: 'flex', alignItems: 'center', gap: 6, flexWrap: 'wrap' }}>
    <span className="mono muted" style={{ fontSize: 10.5, letterSpacing: '0.05em', textTransform: 'uppercase' }}>
      {label}:
    </span>
    {options.map((opt) => (
      <button
        key={opt.id}
        type="button"
        aria-pressed={value === opt.id}
        className={`glass-btn glass-btn-sm ${value === opt.id ? 'glass-btn-active' : ''}`}
        onClick={() => onChange(opt.id)}
      >
        {opt.text}
      </button>
    ))}
  </div>
);
