import React, { useRef, useState } from 'react';
import {
  UploadCloud,
  ShieldCheck,
  ShieldAlert,
  Activity,
  Gauge,
  Clock,
  Image as ImageIcon,
  Mic,
  Video,
  FileText,
  ArrowUpRight,
  Cpu,
  FolderOpen,
  Users,
  Lock,
} from 'lucide-react';
import {
  BackendHealth,
  BenchmarkMetrics,
  ForensicSample,
  Modality,
  PipelineDetectorHealth,
} from '../../types/forensics';
import { VERITAS_TEAM } from '../../data/samples';
import { classifySample } from '../../services/inferenceAdapter';
import { GlassCard } from '../GlassCard';

interface OverviewViewProps {
  samples: ForensicSample[];
  metrics: BenchmarkMetrics;
  pipeline: PipelineDetectorHealth[];
  backendHealth: BackendHealth;
  localFiles: Array<{ name: string; path: string; modality: Modality; sizeBytes: number }>;
  threshold: number;
  onSelectSample: (sampleId: string) => void;
  onQuickUpload: (file: File, modality: Modality) => void;
  onScanLocalFile: (item: { name: string; path: string; modality: Modality; sizeBytes: number }) => void;
  onNavigateLab: () => void;
  onNavigateAnalyzer: (modality?: Modality) => void;
}

export const OverviewView: React.FC<OverviewViewProps> = ({
  samples,
  metrics,
  pipeline,
  backendHealth,
  localFiles,
  threshold,
  onSelectSample,
  onQuickUpload,
  onScanLocalFile,
  onNavigateLab,
  onNavigateAnalyzer,
}) => {
  const inputRef = useRef<HTMLInputElement>(null);
  const [dragOver, setDragOver] = useState(false);

  const syntheticCaught = metrics.tp + metrics.fp;
  const meanConf =
    samples.length > 0
      ? Math.round(
          (samples.reduce((acc, s) => acc + Math.max(s.syntheticProbability, 1 - s.syntheticProbability), 0) /
            samples.length) *
            100
        )
      : 0;
  const avgLatency =
    samples.length > 0
      ? Math.round(samples.reduce((acc, s) => acc + s.latencyMs, 0) / samples.length)
      : 0;

  const dispatchFile = (file: File) => {
    const modality: Modality = file.type.startsWith('audio/')
      ? 'audio'
      : file.type.startsWith('video/')
        ? 'video'
        : file.type.startsWith('text/') || /\.(txt|md|csv)$/i.test(file.name)
          ? 'text'
          : 'image';
    onQuickUpload(file, modality);
  };

  return (
    <div className="view-enter" style={{ display: 'flex', flexDirection: 'column', gap: 18 }}>
      {/* Minimal Optical Forensics Hero + Quick Dropzone */}
      <GlassCard accent="cyan">
        <div
          style={{
            padding: '26px 26px',
            display: 'grid',
            gridTemplateColumns: 'repeat(auto-fit, minmax(290px, 1fr))',
            gap: 24,
            alignItems: 'center',
          }}
        >
          <div style={{ display: 'flex', flexDirection: 'column', gap: 12 }}>
            <div style={{ display: 'flex', alignItems: 'center', gap: 8, flexWrap: 'wrap' }}>
              <span className="glass-pill mono" style={{ color: '#4ce8ff', borderColor: 'rgba(76,232,255,0.36)' }}>
                VERITAS LABS // OPTICAL FORENSICS
              </span>
              <span
                className="glass-pill mono"
                style={{
                  color: backendHealth.connected ? '#2ce59b' : '#4ce8ff',
                  borderColor: backendHealth.connected ? 'rgba(44,229,155,0.38)' : 'rgba(76,232,255,0.32)',
                }}
              >
                {backendHealth.connected ? '● NEURAL ML API ONLINE' : '● REAL LOCAL SIGNAL ENGINE'}
              </span>
            </div>
            <h1 style={{ fontSize: 'clamp(28px, 3.3vw, 40px)', lineHeight: 1.08, fontWeight: 700 }}>
              Enterprise Deepfake &amp; Digital Identity Verification
            </h1>
            <p className="muted" style={{ margin: 0, maxWidth: 560, fontSize: 14, lineHeight: 1.6 }}>
              Analyze real photos, voice notes, video streams, and text documents using pretrained neural models
              (<strong>ViT-B/16</strong>, <strong>Wav2Vec2 ASVspoof</strong>, <strong>DistilBERT HC3</strong>) fused
              with deterministic pixel ELA, FFT spectral, acoustic, and C2PA provenance telemetry.
            </p>
            <div style={{ display: 'flex', gap: 10, flexWrap: 'wrap', marginTop: 4 }}>
              <button
                type="button"
                className="glass-btn glass-btn-primary"
                onClick={() => onNavigateAnalyzer('image')}
              >
                <span>Open Analyzer Studio</span>
                <ArrowUpRight size={15} aria-hidden="true" />
              </button>
              <button type="button" className="glass-btn" onClick={() => onNavigateAnalyzer('text')}>
                <FileText size={14} aria-hidden="true" />
                <span>Verify Text</span>
              </button>
              <button type="button" className="glass-btn" onClick={onNavigateLab}>
                <span>Datasets &amp; {samples.length} Samples</span>
              </button>
            </div>
          </div>

          {/* Quick Drag & Drop Verification Zone */}
          <div
            className={`dropzone ${dragOver ? 'dropzone-active' : ''}`}
            onDragOver={(e) => {
              e.preventDefault();
              setDragOver(true);
            }}
            onDragLeave={() => setDragOver(false)}
            onDrop={(e) => {
              e.preventDefault();
              setDragOver(false);
              const f = e.dataTransfer.files?.[0];
              if (f) dispatchFile(f);
            }}
            style={{
              padding: '28px 22px',
              display: 'flex',
              flexDirection: 'column',
              alignItems: 'center',
              justifyContent: 'center',
              textAlign: 'center',
              gap: 10,
              cursor: 'pointer',
            }}
            onClick={() => inputRef.current?.click()}
            role="button"
            tabIndex={0}
            aria-label="Drop image, audio, or video file to verify, or press Enter to browse"
            onKeyDown={(e) => {
              if (e.key === 'Enter' || e.key === ' ') {
                e.preventDefault();
                inputRef.current?.click();
              }
            }}
          >
            <div
              style={{
                width: 48,
                height: 48,
                borderRadius: '50%',
                display: 'grid',
                placeItems: 'center',
                background: 'rgba(76, 232, 255, 0.14)',
                border: '1px solid rgba(76, 232, 255, 0.4)',
                boxShadow: '0 0 24px rgba(76, 232, 255, 0.25)',
              }}
            >
              <UploadCloud size={22} color="#4ce8ff" aria-hidden="true" />
            </div>
            <div>
              <div style={{ fontWeight: 600, fontSize: 14.5, color: '#f2f5fa' }}>
                Drop media for instant optical scan
              </div>
              <div className="muted" style={{ fontSize: 12, marginTop: 3 }}>
                Supports real JPG/PNG/WEBP, WAV/MP3, or MP4/WEBM files — hashed locally via SHA-256
              </div>
            </div>
            <div style={{ display: 'flex', gap: 6, flexWrap: 'wrap', justifyContent: 'center', marginTop: 4 }}>
              <span className="glass-pill"><ImageIcon size={11} aria-hidden="true" /> Image</span>
              <span className="glass-pill"><Mic size={11} aria-hidden="true" /> Audio</span>
              <span className="glass-pill"><Video size={11} aria-hidden="true" /> Video</span>
              <span className="glass-pill"><FileText size={11} aria-hidden="true" /> Text</span>
            </div>
            <input
              ref={inputRef}
              type="file"
              accept="image/*,audio/*,video/*,text/*,.txt,.md,.ogg,.opus"
              className="visually-hidden"
              onChange={(e) => {
                const f = e.target.files?.[0];
                if (f) dispatchFile(f);
                e.target.value = '';
              }}
            />
          </div>
        </div>
      </GlassCard>

      {/* Quick-Test Local Workspace Media Strip (when FastAPI discovers files) */}
      {localFiles.length > 0 && (
        <GlassCard>
          <div style={{ padding: '14px 18px', display: 'flex', alignItems: 'center', justifyContent: 'space-between', flexWrap: 'wrap', gap: 12 }}>
            <div style={{ display: 'flex', alignItems: 'center', gap: 9 }}>
              <FolderOpen size={16} color="#4ce8ff" aria-hidden="true" />
              <div>
                <div style={{ fontWeight: 600, fontSize: 13 }}>Detected Workspace Test Media</div>
                <div className="muted" style={{ fontSize: 11.5 }}>
                  One-click neural &amp; signal scan on files in your project folder
                </div>
              </div>
            </div>
            <div style={{ display: 'flex', gap: 8, flexWrap: 'wrap' }}>
              {localFiles.map((lf) => (
                <button
                  key={lf.path}
                  type="button"
                  className="glass-btn glass-btn-sm"
                  onClick={() => onScanLocalFile(lf)}
                >
                  {lf.modality === 'image' ? (
                    <ImageIcon size={12} color="#4ce8ff" aria-hidden="true" />
                  ) : lf.modality === 'audio' ? (
                    <Mic size={12} color="#2ce59b" aria-hidden="true" />
                  ) : (
                    <Video size={12} color="#ffb347" aria-hidden="true" />
                  )}
                  <span>{lf.name}</span>
                  <span className="mono muted" style={{ fontSize: 10 }}>
                    {(lf.sizeBytes / 1024).toFixed(0)} KB
                  </span>
                </button>
              ))}
            </div>
          </div>
        </GlassCard>
      )}

      {/* Live KPI Ribbon */}
      <div className="grid-kpi">
        <KpiCard
          label="Samples Verified"
          value={String(samples.length)}
          sub="Image · Audio · Video"
          icon={<ShieldCheck size={16} color="#4ce8ff" aria-hidden="true" />}
        />
        <KpiCard
          label="Flagged Synthetic"
          value={String(syntheticCaught)}
          sub={`At ${(threshold * 100).toFixed(0)}% cutoff`}
          icon={<ShieldAlert size={16} color="#ff6b8f" aria-hidden="true" />}
          valueColor="#ff6b8f"
        />
        <KpiCard
          label="Mean Confidence"
          value={`${meanConf}%`}
          sub="Ensemble consensus"
          icon={<Gauge size={16} color="#2ce59b" aria-hidden="true" />}
          valueColor="#2ce59b"
        />
        <KpiCard
          label="Avg. Latency"
          value={`${avgLatency} ms`}
          sub="End-to-end scan"
          icon={<Clock size={16} color="#f2f5fa" aria-hidden="true" />}
        />
        <KpiCard
          label="Model AUC"
          value={metrics.auc.toFixed(3)}
          sub={`F1 ${(metrics.f1 * 100).toFixed(1)}%`}
          icon={<Activity size={16} color="#ffb347" aria-hidden="true" />}
          valueColor="#ffb347"
        />
      </div>

      {/* Bottom Two-Column Section: Recent Verification Feed + Pipeline Health */}
      <div className="overview-bottom-grid">
        <GlassCard>
          <div style={{ padding: 20 }}>
            <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: 14, gap: 8 }}>
              <div>
                <h2 style={{ fontSize: 17 }}>Recent Verification Feed</h2>
                <p className="muted" style={{ margin: '2px 0 0', fontSize: 12 }}>
                  Click any entry to reopen its full forensic breakdown in the Analyzer
                </p>
              </div>
              <button type="button" className="glass-btn glass-btn-sm" onClick={onNavigateLab}>
                View All
              </button>
            </div>

            <div className="table-scroll">
              <table className="forensic-table">
                <caption className="visually-hidden">Recent media verification feed</caption>
                <thead>
                  <tr>
                    <th scope="col">Case</th>
                    <th scope="col">Media Sample</th>
                    <th scope="col">Modality</th>
                    <th scope="col">Verdict</th>
                    <th scope="col" style={{ textAlign: 'right' }}>Risk</th>
                  </tr>
                </thead>
                <tbody>
                  {samples.slice(0, 7).map((s) => {
                    const v = classifySample(s, threshold);
                    const ModIcon =
                      s.modality === 'image'
                        ? ImageIcon
                        : s.modality === 'audio'
                          ? Mic
                          : s.modality === 'text'
                            ? FileText
                            : Video;
                    return (
                      <tr
                        key={s.id}
                        style={{ cursor: 'pointer' }}
                        onClick={() => onSelectSample(s.id)}
                      >
                        <td className="mono muted" style={{ fontSize: 11.5 }}>{s.id}</td>
                        <td>
                          <button
                            type="button"
                            onClick={(e) => {
                              e.stopPropagation();
                              onSelectSample(s.id);
                            }}
                            style={{
                              background: 'none',
                              border: 0,
                              padding: 0,
                              color: '#f2f5fa',
                              fontWeight: 500,
                              fontSize: 12.5,
                              cursor: 'pointer',
                              textAlign: 'left',
                            }}
                          >
                            {s.title}
                          </button>
                          <div className="muted-dim" style={{ fontSize: 11 }}>{s.subtitle}</div>
                        </td>
                        <td>
                          <span className="glass-pill mono" style={{ textTransform: 'uppercase', fontSize: 10 }}>
                            <ModIcon size={11} aria-hidden="true" />
                            {s.modality}
                          </span>
                        </td>
                        <td>
                          <span className={`verdict-chip verdict-${v.tone}`}>
                            {v.verdictLabel}
                          </span>
                        </td>
                        <td className="mono" style={{ textAlign: 'right', fontWeight: 600 }}>
                          {Math.round(s.syntheticProbability * 100)}%
                        </td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>
          </div>
        </GlassCard>

        {/* Live Pipeline Health & Ensemble Status Strip */}
        <GlassCard>
          <div style={{ padding: 20 }}>
            <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: 14 }}>
              <div>
                <h2 style={{ fontSize: 17 }}>Pipeline Health &amp; Ensemble</h2>
                <p className="muted" style={{ margin: '2px 0 0', fontSize: 12 }}>
                  Real-time telemetry across active detector modules
                </p>
              </div>
              <Cpu size={16} color="#4ce8ff" aria-hidden="true" />
            </div>

            <div style={{ display: 'flex', flexDirection: 'column', gap: 11 }}>
              {pipeline.map((p) => (
                <div
                  key={p.id}
                  style={{
                    padding: '11px 12px',
                    borderRadius: 12,
                    background: 'rgba(255,255,255,0.03)',
                    border: '1px solid rgba(255,255,255,0.08)',
                    display: 'flex',
                    flexDirection: 'column',
                    gap: 7,
                  }}
                >
                  <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', gap: 8 }}>
                    <div style={{ display: 'flex', alignItems: 'center', gap: 8 }}>
                      <span
                        aria-hidden="true"
                        style={{
                          width: 7,
                          height: 7,
                          borderRadius: '50%',
                          background: '#2ce59b',
                          boxShadow: '0 0 10px #2ce59b',
                        }}
                      />
                      <span style={{ fontWeight: 600, fontSize: 12.5 }}>{p.name}</span>
                    </div>
                    <span className="mono muted" style={{ fontSize: 10.5 }}>{p.version}</span>
                  </div>
                  <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: 11 }} className="mono muted">
                    <span>{p.modality}</span>
                    <span>{p.latencyMs} ms · {p.throughput}</span>
                  </div>
                  <div className="glass-bar-track" style={{ height: 5 }}>
                    <div
                      className="glass-bar-fill"
                      style={{
                        width: `${p.loadPct}%`,
                        background: 'linear-gradient(90deg, #2ce59b, #4ce8ff)',
                      }}
                    />
                  </div>
                </div>
              ))}
            </div>
          </div>
        </GlassCard>
      </div>

      {/* Company Credibility & Research Team Strip */}
      <GlassCard>
        <div style={{ padding: 20 }}>
          <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', flexWrap: 'wrap', gap: 10, marginBottom: 14 }}>
            <div style={{ display: 'flex', alignItems: 'center', gap: 9 }}>
              <Users size={16} color="#4ce8ff" aria-hidden="true" />
              <div>
                <h2 style={{ fontSize: 16 }}>VERITAS Labs — Applied Forensics Team</h2>
                <p className="muted" style={{ margin: '2px 0 0', fontSize: 11.5 }}>
                  Trained &amp; benchmarked on CIFAKE, FaceForensics++, ASVspoof 2019/2021, HC3 &amp; Defactify
                </p>
              </div>
            </div>
            <span className="glass-pill mono" style={{ color: '#2ce59b', borderColor: 'rgba(44,229,155,0.34)' }}>
              <Lock size={11} aria-hidden="true" /> ZERO CLOUD RETENTION · LOCAL PROCESSING
            </span>
          </div>

          <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(220px, 1fr))', gap: 12 }}>
            {VERITAS_TEAM.map((m) => (
              <div
                key={m.name}
                style={{
                  padding: '12px 14px',
                  borderRadius: 12,
                  background: 'rgba(255,255,255,0.03)',
                  border: '1px solid rgba(255,255,255,0.08)',
                }}
              >
                <div style={{ fontWeight: 600, fontSize: 13 }}>{m.name}</div>
                <div style={{ fontSize: 11.5, color: '#4ce8ff', marginTop: 2 }}>{m.role}</div>
                <div className="muted-dim" style={{ fontSize: 11, marginTop: 4 }}>{m.focus}</div>
              </div>
            ))}
          </div>
        </div>
      </GlassCard>
    </div>
  );
};

interface KpiCardProps {
  label: string;
  value: string;
  sub: string;
  icon: React.ReactNode;
  valueColor?: string;
}

const KpiCard: React.FC<KpiCardProps> = ({ label, value, sub, icon, valueColor = '#f2f5fa' }) => (
  <GlassCard>
    <div style={{ padding: '16px 18px', display: 'flex', flexDirection: 'column', gap: 8 }}>
      <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
        <span className="mono muted" style={{ fontSize: 10.5, letterSpacing: '0.06em', textTransform: 'uppercase' }}>
          {label}
        </span>
        {icon}
      </div>
      <div className="mono" style={{ fontSize: 28, fontWeight: 600, lineHeight: 1.05, color: valueColor }}>
        {value}
      </div>
      <div className="muted-dim" style={{ fontSize: 11.5 }}>{sub}</div>
    </div>
  </GlassCard>
);
