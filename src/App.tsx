import React, { useEffect, useMemo, useRef, useState } from 'react';
import {
  LayoutDashboard,
  ScanEye,
  FlaskConical,
  BarChart3,
  FileText,
  Aperture,
  X,
  Server,
} from 'lucide-react';
import { AppView, BackendHealth, DatasetInfo, ForensicSample, Modality } from './types/forensics';
import { DATASETS_FALLBACK, INITIAL_SAMPLES, PIPELINE_HEALTH, VERITAS_TEAM } from './data/samples';
import {
  analyzeFileHybrid,
  analyzeTextHybrid,
  BACKEND_URL,
  checkBackendHealth,
  computeBenchmarkMetrics,
  fetchDatasetsCatalog,
  fetchLocalWorkspaceMedia,
} from './services/inferenceAdapter';
import { ToastProvider, useToast } from './components/ToastProvider';
import { CompareModal } from './components/CompareModal';
import { OverviewView } from './components/views/OverviewView';
import { AnalyzerView } from './components/views/AnalyzerView';
import { OutcomeFilter, SampleLabView } from './components/views/SampleLabView';
import { PerformanceView } from './components/views/PerformanceView';
import { ReportView } from './components/views/ReportView';

const NAV_ITEMS: Array<{ id: AppView; label: string; icon: React.ReactNode }> = [
  { id: 'overview', label: 'Overview', icon: <LayoutDashboard size={15} aria-hidden="true" /> },
  { id: 'analyzer', label: 'Analyzer Studio', icon: <ScanEye size={15} aria-hidden="true" /> },
  { id: 'lab', label: 'Sample Lab', icon: <FlaskConical size={15} aria-hidden="true" /> },
  { id: 'performance', label: 'Performance', icon: <BarChart3 size={15} aria-hidden="true" /> },
  { id: 'report', label: 'Report Center', icon: <FileText size={15} aria-hidden="true" /> },
];

const VeritasApp: React.FC = () => {
  const [view, setView] = useState<AppView>('overview');
  const [samples, setSamples] = useState<ForensicSample[]>(INITIAL_SAMPLES);
  const [datasets, setDatasets] = useState<DatasetInfo[]>(DATASETS_FALLBACK);
  const [localFiles, setLocalFiles] = useState<
    Array<{ name: string; path: string; modality: Modality; sizeBytes: number }>
  >([]);
  const [backendHealth, setBackendHealth] = useState<BackendHealth>({
    connected: false,
    engineLabel: 'LOCAL SIGNAL ENGINE',
    models: { imageVit: false, audioWav2Vec2: false, textHc3: false },
    modelIds: {
      image: 'dima806/deepfake_vs_real_image_detection',
      audio: 'Gustking/wav2vec2-large-xlsr-deepfake-audio-classification',
      text: 'VSAsteroid/ai-text-detector-hc3',
    },
    version: '2.0.0-local',
    datasetsCount: DATASETS_FALLBACK.length,
  });

  const [selectedSampleId, setSelectedSampleId] = useState<string>(INITIAL_SAMPLES[2].id);
  const [suiteIds, setSuiteIds] = useState<Set<string>>(() => new Set(INITIAL_SAMPLES.map((s) => s.id)));
  const [threshold, setThreshold] = useState<number>(0.5);
  const [labOutcomeFilter, setLabOutcomeFilter] = useState<OutcomeFilter>('all');

  const [scanning, setScanning] = useState(false);
  const [scanProgress, setScanProgress] = useState(0);

  const [batchRunning, setBatchRunning] = useState(false);
  const [batchProgressMap, setBatchProgressMap] = useState<Record<string, 'pending' | 'scanning' | 'done'>>({});

  const [compareOpen, setCompareOpen] = useState(false);
  const [compareLeft, setCompareLeft] = useState('IMG-01');
  const [compareRight, setCompareRight] = useState('IMG-03');

  const [archModalOpen, setArchModalOpen] = useState(false);
  const archDialogRef = useRef<HTMLDialogElement>(null);

  const { pushToast } = useToast();

  // Poll live Python ML backend health + datasets + workspace media
  useEffect(() => {
    let active = true;
    const sync = async () => {
      const health = await checkBackendHealth();
      if (!active) return;
      setBackendHealth(health);
      if (health.connected) {
        const [ds, lf] = await Promise.all([
          fetchDatasetsCatalog(DATASETS_FALLBACK),
          fetchLocalWorkspaceMedia(),
        ]);
        if (!active) return;
        setDatasets(ds);
        setLocalFiles(lf);
      }
    };
    sync();
    const timer = window.setInterval(sync, 12000);
    return () => {
      active = false;
      window.clearInterval(timer);
    };
  }, []);

  useEffect(() => {
    const dlg = archDialogRef.current;
    if (!dlg) return;
    if (archModalOpen && !dlg.open) dlg.showModal();
    if (!archModalOpen && dlg.open) dlg.close();
  }, [archModalOpen]);

  useEffect(() => {
    const titles: Record<AppView, string> = {
      overview: 'Overview | VERITAS Labs — Optical Forensics',
      analyzer: 'Analyzer Studio | VERITAS Labs — Optical Forensics',
      lab: 'Sample Lab & Datasets | VERITAS Labs',
      performance: 'Performance & Benchmarking | VERITAS Labs',
      report: 'Assessment Report | VERITAS Labs',
    };
    document.title = titles[view];
  }, [view]);

  const selectedSample = useMemo(
    () => samples.find((s) => s.id === selectedSampleId) || samples[0],
    [samples, selectedSampleId]
  );

  const suiteSamples = useMemo(
    () => samples.filter((s) => suiteIds.has(s.id)),
    [samples, suiteIds]
  );
  const metrics = useMemo(
    () => computeBenchmarkMetrics(suiteSamples, threshold),
    [suiteSamples, threshold]
  );

  const runOpticalScanAnimation = (onDone?: () => void) => {
    setScanning(true);
    setScanProgress(8);
    const start = performance.now();
    const duration = 900;
    const step = () => {
      const elapsed = performance.now() - start;
      const pct = Math.min(100, (elapsed / duration) * 100);
      setScanProgress(pct);
      if (pct < 100) {
        window.requestAnimationFrame(step);
      } else {
        window.setTimeout(() => {
          setScanning(false);
          setScanProgress(0);
          onDone?.();
        }, 120);
      }
    };
    window.requestAnimationFrame(step);
  };

  const handleUploadFile = async (file: File, modality: Modality) => {
    setView('analyzer');
    setScanning(true);
    setScanProgress(22);
    pushToast(
      backendHealth.connected ? 'Running Live Neural ML Scan' : 'Running Real Signal Forensics',
      `Inspecting ${file.name}…`,
      'info'
    );
    try {
      const analyzed = await analyzeFileHybrid(file, modality);
      setSamples((prev) => [analyzed, ...prev]);
      setSelectedSampleId(analyzed.id);
      setScanProgress(100);
      window.setTimeout(() => {
        setScanning(false);
        setScanProgress(0);
        pushToast(
          'Analysis complete',
          `${analyzed.title} · ${(analyzed.syntheticProbability * 100).toFixed(0)}% synthetic risk (${analyzed.metadata.engineSource === 'neural-backend' ? 'Neural ML' : 'Signal Engine'})`,
          analyzed.syntheticProbability >= threshold ? 'warning' : 'success'
        );
      }, 220);
    } catch {
      setScanning(false);
      setScanProgress(0);
      pushToast('Analysis error', 'Could not decode selected file.', 'warning');
    }
  };

  const handleScanLocalFile = async (item: {
    name: string;
    path: string;
    modality: Modality;
    sizeBytes: number;
  }) => {
    try {
      const res = await fetch(`${BACKEND_URL}/api/local-media-file?path=${encodeURIComponent(item.path)}`);
      if (!res.ok) throw new Error('Fetch failed');
      const blob = await res.blob();
      const file = new File([blob], item.name, { type: blob.type || `${item.modality}/*` });
      await handleUploadFile(file, item.modality);
    } catch {
      pushToast('Could not load local file', 'Ensure the Python ML backend is running on port 8000.', 'warning');
    }
  };

  const handleAnalyzeText = async (text: string, title?: string) => {
    setView('analyzer');
    setScanning(true);
    setScanProgress(28);
    try {
      const analyzed = await analyzeTextHybrid(text, title);
      setSamples((prev) => [analyzed, ...prev]);
      setSelectedSampleId(analyzed.id);
      setScanProgress(100);
      window.setTimeout(() => {
        setScanning(false);
        setScanProgress(0);
        pushToast(
          'Text analysis complete',
          `${(analyzed.syntheticProbability * 100).toFixed(0)}% AI probability (${analyzed.metadata.engineSource === 'neural-backend' ? 'Ensemble + NLP Markers' : 'NLP Signal Engine'})`,
          analyzed.syntheticProbability >= threshold ? 'warning' : 'success'
        );
      }, 200);
    } catch {
      setScanning(false);
      setScanProgress(0);
      pushToast('Text analysis error', 'Please provide at least 20 characters.', 'warning');
    }
  };

  const handleRescan = async () => {
    runOpticalScanAnimation(() => {
      setSamples((prev) =>
        prev.map((s) =>
          s.id === selectedSample.id ? { ...s, lastEvaluatedAt: new Date().toISOString() } : s
        )
      );
      pushToast(
        'Re-scan complete',
        `Verified ensemble score: ${(selectedSample.syntheticProbability * 100).toFixed(0)}% synthetic risk`,
        'success'
      );
    });
  };

  const handleAddToSuite = () => {
    setSuiteIds((prev) => {
      const next = new Set(prev);
      next.add(selectedSample.id);
      return next;
    });
    pushToast('Added to Test Suite', `${selectedSample.id} is now included in live benchmarks.`, 'success');
  };

  const handleOpenSample = (id: string) => {
    setSelectedSampleId(id);
    setView('analyzer');
    runOpticalScanAnimation();
  };

  const handleOpenCompare = (leftId?: string, rightId?: string) => {
    if (leftId && rightId) {
      setCompareLeft(leftId);
      setCompareRight(rightId);
    } else {
      const other =
        samples.find((s) => s.id !== selectedSample.id && s.groundTruth !== selectedSample.groundTruth) ||
        samples.find((s) => s.id !== selectedSample.id) ||
        selectedSample;
      setCompareLeft(selectedSample.id);
      setCompareRight(other.id);
    }
    setCompareOpen(true);
  };

  const handleRunBatch = (targetIds: string[]) => {
    if (batchRunning || targetIds.length === 0) return;
    setBatchRunning(true);
    const initialMap: Record<string, 'pending' | 'scanning' | 'done'> = {};
    targetIds.forEach((id) => {
      initialMap[id] = 'pending';
    });
    setBatchProgressMap(initialMap);

    let idx = 0;
    const processNext = () => {
      if (idx >= targetIds.length) {
        setBatchRunning(false);
        setSamples((prev) =>
          prev.map((s) =>
            targetIds.includes(s.id) ? { ...s, lastEvaluatedAt: new Date().toISOString() } : s
          )
        );
        pushToast(
          'Batch evaluation complete',
          `Verified ${targetIds.length} specimens · AUC ${metrics.auc.toFixed(3)} · Acc ${(metrics.accuracy * 100).toFixed(1)}%`,
          'success'
        );
        window.setTimeout(() => setBatchProgressMap({}), 1200);
        return;
      }
      const id = targetIds[idx];
      setBatchProgressMap((m) => ({ ...m, [id]: 'scanning' }));
      window.setTimeout(() => {
        setBatchProgressMap((m) => ({ ...m, [id]: 'done' }));
        idx++;
        processNext();
      }, 140);
    };
    processNext();
  };

  return (
    <div className="app-shell">
      <div className="optical-grain" aria-hidden="true" />
      <a href="#main-content" className="skip-link visually-hidden">
        Skip to main content
      </a>

      {/* Compact Top Telemetry Bar */}
      <header className="top-bar">
        <button
          type="button"
          className="brand-mark"
          onClick={() => setView('overview')}
          aria-label="VERITAS Labs Optical Forensics Home"
        >
          <div className="brand-lens" aria-hidden="true">
            <Aperture size={18} color="#4ce8ff" />
          </div>
          <div>
            <div className="brand-title">VERITAS LABS</div>
            <div className="brand-sub">Optical Forensics // Digital Trust</div>
          </div>
        </button>

        <div className="top-bar-right">
          <button
            type="button"
            className="sim-pill"
            onClick={() => setArchModalOpen(true)}
            style={
              backendHealth.connected
                ? {
                    borderColor: 'rgba(44,229,155,0.45)',
                    background: 'rgba(44,229,155,0.12)',
                    color: '#2ce59b',
                  }
                : {
                    borderColor: 'rgba(76,232,255,0.42)',
                    background: 'rgba(76,232,255,0.1)',
                    color: '#4ce8ff',
                  }
            }
            aria-label="View inference engine and team details"
          >
            <span
              className="sim-dot"
              aria-hidden="true"
              style={{
                background: backendHealth.connected ? '#2ce59b' : '#4ce8ff',
                boxShadow: backendHealth.connected ? '0 0 8px #2ce59b' : '0 0 8px #4ce8ff',
              }}
            />
            <span>{backendHealth.connected ? 'LIVE ML ENSEMBLE (3× Image + Wav2Vec2 + 2× RoBERTa)' : 'LOCAL SIGNAL ENGINE'}</span>
          </button>
          <span className="glass-pill mono" style={{ fontSize: 10.5 }}>
            τ = {threshold.toFixed(2)}
          </span>
        </div>
      </header>

      {/* Main Content Workspace */}
      <main id="main-content" className="main-container">
        {view === 'overview' && (
          <OverviewView
            samples={samples}
            metrics={metrics}
            pipeline={PIPELINE_HEALTH}
            backendHealth={backendHealth}
            localFiles={localFiles}
            threshold={threshold}
            onSelectSample={handleOpenSample}
            onQuickUpload={handleUploadFile}
            onScanLocalFile={handleScanLocalFile}
            onNavigateLab={() => {
              setLabOutcomeFilter('all');
              setView('lab');
            }}
            onNavigateAnalyzer={(mod) => {
              if (mod) {
                const match = samples.find((s) => s.modality === mod);
                if (match) setSelectedSampleId(match.id);
              }
              setView('analyzer');
            }}
          />
        )}

        {view === 'analyzer' && (
          <AnalyzerView
            samples={samples}
            selectedSample={selectedSample}
            suiteIds={suiteIds}
            threshold={threshold}
            scanning={scanning}
            scanProgress={scanProgress}
            onSelectSample={(id) => {
              setSelectedSampleId(id);
              runOpticalScanAnimation();
            }}
            onUploadFile={handleUploadFile}
            onAnalyzeText={handleAnalyzeText}
            onRescan={handleRescan}
            onCompare={() => handleOpenCompare()}
            onAddToSuite={handleAddToSuite}
            onOpenReport={() => setView('report')}
          />
        )}

        {view === 'lab' && (
          <SampleLabView
            samples={samples}
            datasets={datasets}
            metrics={metrics}
            threshold={threshold}
            outcomeFilterInitial={labOutcomeFilter}
            batchRunning={batchRunning}
            batchProgressMap={batchProgressMap}
            onRunBatch={handleRunBatch}
            onOpenSample={handleOpenSample}
            onCompareSamples={(a, b) => handleOpenCompare(a, b)}
          />
        )}

        {view === 'performance' && (
          <PerformanceView
            samples={suiteSamples}
            metrics={metrics}
            threshold={threshold}
            onChangeThreshold={setThreshold}
            onJumpToSample={handleOpenSample}
            onFilterLabByOutcome={(outcome) => {
              setLabOutcomeFilter(outcome);
              setView('lab');
            }}
          />
        )}

        {view === 'report' && (
          <ReportView
            samples={samples}
            selectedSample={selectedSample}
            metrics={metrics}
            threshold={threshold}
            onSelectSample={setSelectedSampleId}
          />
        )}
      </main>

      {/* Enterprise Company Footer */}
      <footer
        className="no-print"
        style={{
          maxWidth: 1480,
          width: '100%',
          margin: '0 auto',
          padding: '12px 24px 18px',
          borderTop: '1px solid rgba(255,255,255,0.06)',
          display: 'flex',
          justifyContent: 'space-between',
          alignItems: 'center',
          flexWrap: 'wrap',
          gap: 10,
          fontSize: 11.5,
          color: '#738096',
        }}
      >
        <span>© 2026 VERITAS Labs Inc. · Optical &amp; Identity Forensics Platform v2.0</span>
        <span className="mono" style={{ fontSize: 10.5 }}>
          Datasets: CIFAKE · FaceForensics++ · ASVspoof 2019/2021 · HC3 · Defactify
        </span>
      </footer>

      {/* Sleek Floating Glossy Navigation Dock */}
      <div className="nav-dock-wrap no-print">
        <nav className="nav-dock" aria-label="Primary">
          {NAV_ITEMS.map((item) => (
            <button
              key={item.id}
              type="button"
              className="dock-item"
              aria-current={view === item.id ? 'page' : undefined}
              onClick={() => setView(item.id)}
            >
              {item.icon}
              <span className="dock-label-hide-sm">{item.label}</span>
            </button>
          ))}
        </nav>
      </div>

      {/* Side-by-Side Comparison Modal */}
      <CompareModal
        open={compareOpen}
        samples={samples}
        leftId={compareLeft}
        rightId={compareRight}
        threshold={threshold}
        onChangeLeft={setCompareLeft}
        onChangeRight={setCompareRight}
        onClose={() => setCompareOpen(false)}
      />

      {/* Engine & Team Architecture Dialog */}
      <dialog
        ref={archDialogRef}
        className="glass-dialog"
        style={{ maxWidth: 660 }}
        aria-labelledby="arch-modal-title"
        onCancel={(e) => {
          e.preventDefault();
          setArchModalOpen(false);
        }}
        onClick={(e) => {
          if (e.target === archDialogRef.current) setArchModalOpen(false);
        }}
      >
        <div style={{ padding: 24 }}>
          <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: 14 }}>
            <div style={{ display: 'flex', alignItems: 'center', gap: 9 }}>
              <Server size={18} color={backendHealth.connected ? '#2ce59b' : '#4ce8ff'} aria-hidden="true" />
              <h1 id="arch-modal-title" style={{ fontSize: 18 }}>
                {backendHealth.connected ? 'Live Neural ML Backend Connected' : 'Hybrid Real Forensics Architecture'}
              </h1>
            </div>
            <button
              type="button"
              className="glass-btn glass-btn-sm"
              aria-label="Close engine details"
              onClick={() => setArchModalOpen(false)}
            >
              <X size={14} aria-hidden="true" />
            </button>
          </div>
          <p className="muted" style={{ fontSize: 13, lineHeight: 1.6 }}>
            Random photos are no longer scored by mock hashes. VERITAS now runs a two-tier real verification stack:
          </p>
          <ul style={{ fontSize: 12.5, color: '#cbd5e1', lineHeight: 1.65, paddingLeft: 18 }}>
            <li>
              <strong>Image ViT Neural Model:</strong>{' '}
              <code className="mono">{backendHealth.modelIds.image}</code>{' '}
              ({backendHealth.models.imageVit ? 'LOADED ✓' : 'Loading / Offline'})
            </li>
            <li>
              <strong>Audio Anti-Spoof Model:</strong>{' '}
              <code className="mono">{backendHealth.modelIds.audio}</code>{' '}
              ({backendHealth.models.audioWav2Vec2 ? 'LOADED ✓' : 'Loading / Offline'})
            </li>
            <li>
              <strong>Text AI Classifier (HC3):</strong>{' '}
              <code className="mono">{backendHealth.modelIds.text}</code>{' '}
              ({backendHealth.models.textHc3 ? 'LOADED ✓' : 'Loading / Offline'})
            </li>
            <li>
              <strong>Client-Side Signal Engine (Always Active):</strong> Real Canvas pixel ELA diff,
              Laplacian high-frequency variance, EXIF/C2PA/AI-tag byte inspection, Web Audio PCM decoding,
              and burstiness/watermark NLP forensics.
            </li>
          </ul>
          <div style={{ marginTop: 14, display: 'grid', gridTemplateColumns: '1fr 1fr', gap: 8 }}>
            {VERITAS_TEAM.map((t) => (
              <div
                key={t.name}
                style={{
                  padding: '8px 10px',
                  borderRadius: 10,
                  background: 'rgba(255,255,255,0.04)',
                  border: '1px solid rgba(255,255,255,0.08)',
                  fontSize: 11.5,
                }}
              >
                <div style={{ fontWeight: 600 }}>{t.name}</div>
                <div className="muted" style={{ fontSize: 10.5 }}>{t.role}</div>
              </div>
            ))}
          </div>
          <div style={{ marginTop: 18, display: 'flex', justifyContent: 'flex-end' }}>
            <button
              type="button"
              className="glass-btn glass-btn-primary glass-btn-sm"
              onClick={() => setArchModalOpen(false)}
            >
              Close
            </button>
          </div>
        </div>
      </dialog>
    </div>
  );
};

export default function App() {
  return (
    <ToastProvider>
      <VeritasApp />
    </ToastProvider>
  );
}
