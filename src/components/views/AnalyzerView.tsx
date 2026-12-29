import React, { useState } from 'react';
import { Image as ImageIcon, Mic, Video, FileText } from 'lucide-react';
import { EvidenceItem, ForensicSample, Modality } from '../../types/forensics';
import { ImageLayer } from '../../utils/visualGenerators';
import { GlassCard } from '../GlassCard';
import { ImageForensicsViewport } from '../ImageForensicsViewport';
import { AudioForensicsViewport } from '../AudioForensicsViewport';
import { VideoForensicsViewport } from '../VideoForensicsViewport';
import { TextForensicsViewport } from '../TextForensicsViewport';
import { EvidencePanel } from '../EvidencePanel';

interface AnalyzerViewProps {
  samples: ForensicSample[];
  selectedSample: ForensicSample;
  suiteIds: Set<string>;
  threshold: number;
  scanning: boolean;
  scanProgress: number;
  onSelectSample: (id: string) => void;
  onUploadFile: (file: File, modality: Modality) => void;
  onAnalyzeText: (text: string, title?: string) => void;
  onRescan: () => void;
  onCompare: () => void;
  onAddToSuite: () => void;
  onOpenReport: () => void;
}

const MODALITY_TABS: Array<{ id: Modality; label: string; icon: React.ReactNode }> = [
  { id: 'image', label: 'Image', icon: <ImageIcon size={14} aria-hidden="true" /> },
  { id: 'audio', label: 'Audio', icon: <Mic size={14} aria-hidden="true" /> },
  { id: 'video', label: 'Video', icon: <Video size={14} aria-hidden="true" /> },
  { id: 'text', label: 'Text', icon: <FileText size={14} aria-hidden="true" /> },
];

export const AnalyzerView: React.FC<AnalyzerViewProps> = ({
  samples,
  selectedSample,
  suiteIds,
  threshold,
  scanning,
  scanProgress,
  onSelectSample,
  onUploadFile,
  onAnalyzeText,
  onRescan,
  onCompare,
  onAddToSuite,
  onOpenReport,
}) => {
  const [activeLayer, setActiveLayer] = useState<ImageLayer>('original');
  const [highlightedEvidence, setHighlightedEvidence] = useState<EvidenceItem | null>(null);

  const modalitySamples = samples.filter((s) => s.modality === selectedSample.modality);

  const handleSwitchModality = (modality: Modality) => {
    setHighlightedEvidence(null);
    const first = samples.find((s) => s.modality === modality);
    if (first) onSelectSample(first.id);
  };

  const handleSelectEvidence = (ev: EvidenceItem) => {
    setHighlightedEvidence((prev) => (prev?.id === ev.id ? null : ev));
    if (ev.layerHint && selectedSample.modality === 'image') {
      setActiveLayer(ev.layerHint);
    }
  };

  return (
    <div className="view-enter" style={{ display: 'flex', flexDirection: 'column', gap: 16 }}>
      {/* Modality Switcher + Sample Selector Ribbon */}
      <div
        style={{
          display: 'flex',
          alignItems: 'center',
          justifyContent: 'space-between',
          gap: 12,
          flexWrap: 'wrap',
        }}
      >
        <div>
          <div style={{ display: 'flex', alignItems: 'center', gap: 10, flexWrap: 'wrap' }}>
            <h1 style={{ fontSize: 22, fontWeight: 700 }}>Live Media Authenticity Analyzer</h1>
            {selectedSample.metadata.engineSource && (
              <span
                className="glass-pill mono"
                style={{
                  fontSize: 10,
                  color: selectedSample.metadata.engineSource === 'neural-backend' ? '#2ce59b' : '#4ce8ff',
                  borderColor:
                    selectedSample.metadata.engineSource === 'neural-backend'
                      ? 'rgba(44,229,155,0.4)'
                      : 'rgba(76,232,255,0.36)',
                }}
              >
                {selectedSample.metadata.engineSource === 'neural-backend'
                  ? '● NEURAL ML'
                  : '● SIGNAL FORENSICS'}
              </span>
            )}
          </div>
          <p className="muted" style={{ margin: '2px 0 0', fontSize: 12.5 }}>
            {selectedSample.title} — {selectedSample.subtitle}
          </p>
        </div>

        <div className="segmented-tabs" role="tablist" aria-label="Media modality">
          {MODALITY_TABS.map((tab) => (
            <button
              key={tab.id}
              type="button"
              role="tab"
              aria-selected={selectedSample.modality === tab.id}
              className="segmented-tab"
              onClick={() => handleSwitchModality(tab.id)}
            >
              {tab.icon}
              <span>{tab.label}</span>
            </button>
          ))}
        </div>
      </div>

      {/* Quick Sample Pill Selector */}
      <div style={{ display: 'flex', gap: 8, overflowX: 'auto', paddingBottom: 4 }}>
        {modalitySamples.map((s) => {
          const active = s.id === selectedSample.id;
          return (
            <button
              key={s.id}
              type="button"
              onClick={() => {
                setHighlightedEvidence(null);
                setActiveLayer('original');
                onSelectSample(s.id);
              }}
              className={`glass-btn glass-btn-sm ${active ? 'glass-btn-active' : ''}`}
              style={{ flexShrink: 0 }}
            >
              <span className="mono" style={{ fontSize: 10.5, opacity: 0.78 }}>{s.id}</span>
              <span>{s.title.length > 26 ? `${s.title.slice(0, 26)}…` : s.title}</span>
              <span
                aria-hidden="true"
                style={{
                  width: 6,
                  height: 6,
                  borderRadius: '50%',
                  background: s.syntheticProbability >= threshold ? '#ff3b6b' : '#2ce59b',
                }}
              />
            </button>
          );
        })}
      </div>

      {/* Main Analyzer Split Grid */}
      <div className="analyzer-grid">
        <GlassCard>
          <div style={{ padding: 18 }}>
            {selectedSample.modality === 'image' && (
              <ImageForensicsViewport
                sample={selectedSample}
                activeLayer={activeLayer}
                onChangeLayer={setActiveLayer}
                highlightedEvidence={highlightedEvidence}
                scanning={scanning}
                scanProgress={scanProgress}
                onUploadFile={(file) => onUploadFile(file, 'image')}
              />
            )}
            {selectedSample.modality === 'audio' && (
              <AudioForensicsViewport
                sample={selectedSample}
                highlightedEvidence={highlightedEvidence}
                scanning={scanning}
                scanProgress={scanProgress}
                onUploadFile={(file) => onUploadFile(file, 'audio')}
              />
            )}
            {selectedSample.modality === 'video' && (
              <VideoForensicsViewport
                sample={selectedSample}
                highlightedEvidence={highlightedEvidence}
                scanning={scanning}
                scanProgress={scanProgress}
                onUploadFile={(file) => onUploadFile(file, 'video')}
              />
            )}
            {selectedSample.modality === 'text' && (
              <TextForensicsViewport
                sample={selectedSample}
                highlightedEvidence={highlightedEvidence}
                scanning={scanning}
                scanProgress={scanProgress}
                onAnalyzeText={onAnalyzeText}
                onUploadFile={(file) => onUploadFile(file, 'text')}
              />
            )}

            {/* Provenance Metadata Footer */}
            <div
              style={{
                marginTop: 14,
                paddingTop: 12,
                borderTop: '1px solid rgba(255,255,255,0.08)',
                display: 'grid',
                gridTemplateColumns: 'repeat(auto-fit, minmax(175px, 1fr))',
                gap: 10,
                fontSize: 11.5,
              }}
            >
              <div>
                <div className="mono muted-dim" style={{ fontSize: 9.5 }}>SHA-256 FINGERPRINT</div>
                <div className="mono" style={{ fontSize: 11, color: '#c7d2e2' }}>
                  {selectedSample.metadata.sha256.slice(0, 18)}…
                </div>
              </div>
              <div>
                <div className="mono muted-dim" style={{ fontSize: 9.5 }}>MODEL / SOURCE</div>
                <div style={{ color: '#c7d2e2' }}>
                  {selectedSample.metadata.modelName || selectedSample.metadata.deviceHint}
                </div>
              </div>
              <div>
                <div className="mono muted-dim" style={{ fontSize: 9.5 }}>FILE SIZE</div>
                <div className="mono" style={{ color: '#c7d2e2' }}>{selectedSample.metadata.fileSize}</div>
              </div>
              <div>
                <div className="mono muted-dim" style={{ fontSize: 9.5 }}>EXIF / PROVENANCE</div>
                <div style={{ color: '#c7d2e2' }}>{selectedSample.metadata.exifSummary}</div>
              </div>
            </div>
          </div>
        </GlassCard>

        <EvidencePanel
          sample={selectedSample}
          threshold={threshold}
          highlightedEvidence={highlightedEvidence}
          onSelectEvidence={handleSelectEvidence}
          onRescan={onRescan}
          onCompare={onCompare}
          onAddToSuite={onAddToSuite}
          onOpenReport={onOpenReport}
          alreadyInSuite={suiteIds.has(selectedSample.id)}
          scanning={scanning}
        />
      </div>
    </div>
  );
};
