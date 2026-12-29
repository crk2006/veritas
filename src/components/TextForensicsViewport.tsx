import React, { useRef, useState } from 'react';
import { Send, Upload, FileText, AlertTriangle, CheckCircle2, Sparkles } from 'lucide-react';
import { EvidenceItem, ForensicSample } from '../types/forensics';
import { OpticalScanOverlay } from './OpticalScanOverlay';

interface TextForensicsViewportProps {
  sample: ForensicSample;
  highlightedEvidence: EvidenceItem | null;
  scanning: boolean;
  scanProgress: number;
  onAnalyzeText: (text: string, title?: string) => void;
  onUploadFile: (file: File) => void;
}

const PRESET_HUMAN =
  `I drove out to the ridge before dawn, mostly because I couldn't sleep and the forecast looked half-decent. My thermos leaked halfway there—typical—so I spent twenty minutes mopping lukewarm coffee off the passenger mat with an old rag. Still worth it. When the fog lifted past the radio tower, the valley looked almost unreal, quiet except for a hawk circling low over the wet grass.`;

const PRESET_AI =
  `In today's fast-paced digital landscape, it is important to note that artificial intelligence plays a crucial role in transforming modern communication. Furthermore, leveraging robust frameworks enables seamless integration across multifaceted industries. Moreover, navigating the complexities of synthetic media underscores the importance of comprehensive verification methodologies. In conclusion, this paradigm shift serves as a testament to the ever-evolving landscape of digital trust.`;

export const TextForensicsViewport: React.FC<TextForensicsViewportProps> = ({
  sample,
  highlightedEvidence,
  scanning,
  scanProgress,
  onAnalyzeText,
  onUploadFile,
}) => {
  const [draft, setDraft] = useState(sample.textContent || '');
  const [draftTitle, setDraftTitle] = useState('');
  const fileRef = useRef<HTMLInputElement>(null);

  const stats = sample.textStats;
  const highlightedIdx = highlightedEvidence?.region?.sentenceIndex;

  const submit = () => {
    const cleaned = draft.trim();
    if (cleaned.length < 20) return;
    onAnalyzeText(cleaned, draftTitle.trim() || `Analyzed Passage (${cleaned.split(/\s+/).length}w)`);
  };

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: 14 }}>
      {/* Text Input & Upload Console */}
      <div
        style={{
          padding: 14,
          borderRadius: 14,
          background: 'rgba(255,255,255,0.03)',
          border: '1px solid rgba(255,255,255,0.1)',
          display: 'flex',
          flexDirection: 'column',
          gap: 10,
        }}
      >
        <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', flexWrap: 'wrap', gap: 8 }}>
          <span className="mono muted" style={{ fontSize: 10.5, letterSpacing: '0.06em' }}>
            PASTE OR UPLOAD TEXT FOR AI-AUTHORSHIP VERIFICATION
          </span>
          <div style={{ display: 'flex', gap: 6, flexWrap: 'wrap' }}>
            <button
              type="button"
              className="glass-btn glass-btn-sm"
              onClick={() => {
                setDraft(PRESET_HUMAN);
                setDraftTitle('Field Journal Sample (Human)');
              }}
            >
              Try Human Sample
            </button>
            <button
              type="button"
              className="glass-btn glass-btn-sm"
              onClick={() => {
                setDraft(PRESET_AI);
                setDraftTitle('LLM Corporate Draft (AI)');
              }}
            >
              <Sparkles size={12} aria-hidden="true" />
              <span>Try AI Sample</span>
            </button>
            <button
              type="button"
              className="glass-btn glass-btn-sm"
              onClick={() => fileRef.current?.click()}
            >
              <Upload size={12} aria-hidden="true" />
              <span>Upload .TXT/.MD</span>
            </button>
            <input
              ref={fileRef}
              type="file"
              accept=".txt,.md,.csv,text/plain"
              className="visually-hidden"
              onChange={(e) => {
                const f = e.target.files?.[0];
                if (f) onUploadFile(f);
                e.target.value = '';
              }}
            />
          </div>
        </div>

        <label htmlFor="veritas-text-input" className="visually-hidden">
          Text passage to analyze
        </label>
        <textarea
          id="veritas-text-input"
          value={draft}
          onChange={(e) => setDraft(e.target.value)}
          placeholder="Paste an email, news article, essay, or transcript (minimum 20 characters) to inspect burstiness, LLM phrasing markers, invisible watermarks, and HC3 DistilBERT classification…"
          rows={4}
          style={{
            width: '100%',
            resize: 'vertical',
            borderRadius: 12,
            padding: '11px 13px',
            background: 'rgba(5, 8, 14, 0.8)',
            border: '1px solid rgba(255,255,255,0.14)',
            color: '#f2f5fa',
            fontFamily: 'var(--font-sans)',
            fontSize: 13,
            lineHeight: 1.55,
          }}
        />

        <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', gap: 10, flexWrap: 'wrap' }}>
          <input
            type="text"
            value={draftTitle}
            onChange={(e) => setDraftTitle(e.target.value)}
            placeholder="Optional document label (e.g., Vendor Email #12)"
            aria-label="Optional document label"
            style={{
              flex: '1 1 200px',
              maxWidth: 320,
              borderRadius: 99,
              padding: '7px 14px',
              background: 'rgba(5, 8, 14, 0.72)',
              border: '1px solid rgba(255,255,255,0.12)',
              color: '#f2f5fa',
              fontSize: 12,
            }}
          />
          <button
            type="button"
            className="glass-btn glass-btn-primary glass-btn-sm"
            disabled={draft.trim().length < 20 || scanning}
            onClick={submit}
          >
            <Send size={13} aria-hidden="true" />
            <span>Analyze Text ({draft.trim().length} chars)</span>
          </button>
        </div>
      </div>

      {/* Sentence-by-Sentence Heatmap Viewport */}
      <div
        style={{
          position: 'relative',
          borderRadius: 18,
          overflow: 'hidden',
          border: '1px solid rgba(255,255,255,0.12)',
          background: '#05080f',
          padding: 18,
          minHeight: 210,
        }}
      >
        <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: 12, flexWrap: 'wrap', gap: 8 }}>
          <span className="mono muted" style={{ fontSize: 10.5, letterSpacing: '0.06em', display: 'inline-flex', alignItems: 'center', gap: 6 }}>
            <FileText size={13} color="#4ce8ff" aria-hidden="true" />
            SENTENCE-LEVEL ATTRIBUTION HEATMAP
          </span>
          <div style={{ display: 'flex', gap: 10, fontSize: 10.5 }} className="mono">
            <span style={{ color: '#2ce59b' }}>● Human</span>
            <span style={{ color: '#ffb347' }}>● Borderline</span>
            <span style={{ color: '#ff6b8f' }}>● AI Pattern</span>
          </div>
        </div>

        <div style={{ display: 'flex', flexDirection: 'column', gap: 8 }}>
          {(stats?.sentences || []).length > 0 ? (
            stats!.sentences.map((s) => {
              const isHigh = s.aiScore >= 0.68;
              const isMid = s.aiScore >= 0.42 && !isHigh;
              const isFocus = highlightedIdx === s.index;
              const bg = isHigh
                ? 'rgba(255, 59, 107, 0.16)'
                : isMid
                  ? 'rgba(255, 179, 71, 0.13)'
                  : 'rgba(44, 229, 155, 0.08)';
              const border = isFocus
                ? '#4ce8ff'
                : isHigh
                  ? 'rgba(255, 59, 107, 0.42)'
                  : isMid
                    ? 'rgba(255, 179, 71, 0.36)'
                    : 'rgba(44, 229, 155, 0.25)';

              return (
                <div
                  key={s.index}
                  className={isFocus ? 'pulse-ring' : undefined}
                  style={{
                    padding: '10px 12px',
                    borderRadius: 10,
                    background: bg,
                    border: `1px solid ${border}`,
                    fontSize: 13.5,
                    lineHeight: 1.55,
                    color: '#f2f5fa',
                  }}
                >
                  <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: 4, gap: 8 }}>
                    <span className="mono muted" style={{ fontSize: 10 }}>
                      S{s.index + 1} · {s.wordCount} words
                    </span>
                    <span
                      className="mono"
                      style={{
                        fontSize: 10.5,
                        fontWeight: 600,
                        color: isHigh ? '#ff6b8f' : isMid ? '#ffb347' : '#2ce59b',
                        display: 'inline-flex',
                        alignItems: 'center',
                        gap: 4,
                      }}
                    >
                      {isHigh || isMid ? (
                        <AlertTriangle size={11} aria-hidden="true" />
                      ) : (
                        <CheckCircle2 size={11} aria-hidden="true" />
                      )}
                      {Math.round(s.aiScore * 100)}% AI
                    </span>
                  </div>
                  <div>{s.text}</div>
                  {s.markers.length > 0 && (
                    <div style={{ display: 'flex', flexWrap: 'wrap', gap: 5, marginTop: 6 }}>
                      {s.markers.map((m) => (
                        <span key={m} className="verdict-chip verdict-crimson" style={{ fontSize: 10, padding: '2px 8px' }}>
                          marker: &ldquo;{m}&rdquo;
                        </span>
                      ))}
                    </div>
                  )}
                </div>
              );
            })
          ) : (
            <div className="muted" style={{ padding: 18, textAlign: 'center' }}>
              {sample.textContent || 'Paste text above and click Analyze Text to generate sentence-level attribution.'}
            </div>
          )}
        </div>

        <OpticalScanOverlay active={scanning} modality="text" progress={scanProgress} />
      </div>

      {/* Linguistic Telemetry Ribbon */}
      {stats && (
        <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(120px, 1fr))', gap: 10 }}>
          <StatBox
            label="Burstiness (CV)"
            value={stats.burstiness.toFixed(2)}
            hint={stats.burstiness >= 0.4 ? 'Human-like variance' : 'Uniform cadence'}
            color={stats.burstiness >= 0.4 ? '#2ce59b' : '#ffb347'}
          />
          <StatBox
            label="Lexical Diversity"
            value={stats.lexicalDiversity.toFixed(2)}
            hint="Unique / Total TTR"
            color="#4ce8ff"
          />
          <StatBox
            label="Avg. Sentence"
            value={`${stats.avgSentenceLength}w`}
            hint={`${stats.sentenceCount} sentences`}
            color="#f2f5fa"
          />
          <StatBox
            label="AI Markers"
            value={String(stats.aiPhraseCount)}
            hint="LLM cliché matches"
            color={stats.aiPhraseCount > 0 ? '#ff6b8f' : '#2ce59b'}
          />
          <StatBox
            label="Zero-Width Chars"
            value={String(stats.zeroWidthCount)}
            hint="Hidden Unicode"
            color={stats.zeroWidthCount > 0 ? '#ff6b8f' : '#2ce59b'}
          />
        </div>
      )}
    </div>
  );
};

const StatBox: React.FC<{ label: string; value: string; hint: string; color: string }> = ({
  label,
  value,
  hint,
  color,
}) => (
  <div
    style={{
      padding: '10px 12px',
      borderRadius: 12,
      background: 'rgba(255,255,255,0.03)',
      border: '1px solid rgba(255,255,255,0.09)',
    }}
  >
    <div className="mono muted" style={{ fontSize: 9.5, textTransform: 'uppercase' }}>{label}</div>
    <div className="mono" style={{ fontSize: 20, fontWeight: 600, color, marginTop: 2 }}>{value}</div>
    <div className="muted-dim" style={{ fontSize: 10.5 }}>{hint}</div>
  </div>
);
