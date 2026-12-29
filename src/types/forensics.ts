export type Modality = 'image' | 'audio' | 'video' | 'text';

export type VerdictLabel =
  | 'Authentic'
  | 'Manipulated / Spliced'
  | 'AI-Generated Image'
  | 'Face-Swap Deepfake'
  | 'Synthetic Voice Clone'
  | 'AI-Generated Text'
  | 'Uncertain / Borderline';

export type GroundTruth = 'authentic' | 'manipulated';

export type OutcomeCategory = 'TP' | 'TN' | 'FP' | 'FN';

export interface DetectorScore {
  id: string;
  name: string;
  shortName: string;
  category: 'spatial' | 'frequency' | 'temporal' | 'audio' | 'provenance' | 'nlp' | 'neural';
  score: number; // 0..1 probability of synthetic/manipulation
  weight: number; // relative weight summing to ~1
  latencyMs: number;
  status: 'nominal' | 'warning' | 'alert';
  description: string;
  finding: string;
}

export interface EvidenceRegion {
  /** Normalized 0..1 coordinates for image/video viewport highlights */
  x?: number;
  y?: number;
  w?: number;
  h?: number;
  /** Time range in seconds for audio/video */
  startSec?: number;
  endSec?: number;
  /** Video frame index for jumping directly */
  frameIndex?: number;
  /** Frequency band label for audio spectrogram */
  freqLowHz?: number;
  freqHighHz?: number;
  /** Sentence index for text forensics */
  sentenceIndex?: number;
}

export interface EvidenceItem {
  id: string;
  title: string;
  severity: 'low' | 'medium' | 'high' | 'verified';
  confidence: number; // 0..100
  detectorId: string;
  summary: string;
  technicalNote: string;
  region?: EvidenceRegion;
  layerHint?: 'original' | 'ela' | 'fft' | 'landmarks';
}

export interface AudioAnomaly {
  id: string;
  kind: 'breathing-gap' | 'pitch-flatness' | 'spectral-cutoff' | 'phase-discontinuity';
  label: string;
  startSec: number;
  endSec: number;
  severity: 'medium' | 'high';
  description: string;
}

export interface VideoFrameMetric {
  frameIndex: number;
  timeSec: number;
  authenticity: number; // 0..1 (1 = authentic, 0 = synthetic)
  blinkNaturalness: number; // 0..1
  lipSyncDriftMs: number; // 0..180
  headPoseJitter: number; // 0..10
  flagged: boolean;
}

export interface TextSentenceMetric {
  index: number;
  text: string;
  aiScore: number; // 0..1
  wordCount: number;
  markers: string[];
}

export interface TextAnalysisStats {
  wordCount: number;
  sentenceCount: number;
  burstiness: number; // 0..1 (higher = more human variance)
  lexicalDiversity: number; // 0..1 TTR
  avgSentenceLength: number;
  zeroWidthCount: number;
  aiPhraseCount: number;
  sentences: TextSentenceMetric[];
}

export interface SampleMetadata {
  resolution?: string;
  codec?: string;
  sampleRate?: string;
  durationSec?: number;
  fps?: number;
  wordCount?: number;
  fileSize: string;
  capturedAt: string;
  deviceHint: string;
  c2paStatus: 'verified' | 'missing' | 'invalid';
  exifSummary: string;
  mimeType: string;
  sha256: string;
  caseId: string;
  engineSource?: 'neural-backend' | 'local-signal' | 'benchmark-dataset';
  datasetSource?: string;
  modelName?: string;
}

export interface PortraitVisualConfig {
  skinTone: string;
  skinShadow: string;
  bgInner: string;
  bgOuter: string;
  hairColor: string;
  garmentColor: string;
  accentLight: string;
  glasses?: boolean;
  beard?: boolean;
  hairStyle: 'short' | 'bob' | 'swept' | 'bun' | 'bald';
  jawWidth: number;
  faceTiltDeg: number;
  anomalyPattern: 'none' | 'gan-checkerboard' | 'splice-badge' | 'heavy-jpeg' | 'subtle-blend';
  tamperBox?: { x: number; y: number; w: number; h: number };
}

export interface ForensicSample {
  id: string;
  title: string;
  subtitle: string;
  modality: Modality;
  groundTruth: GroundTruth;
  /** Base synthetic/manipulation probability 0..1 from ensemble */
  syntheticProbability: number;
  /** Uncertainty margin +/- percentage points (e.g. 3.4 means +-3.4%) */
  uncertaintyBand: number;
  /** Specific label when flagged synthetic/manipulated */
  syntheticVerdictType: Exclude<VerdictLabel, 'Authentic' | 'Uncertain / Borderline'>;
  latencyMs: number;
  isEdgeCase?: boolean;
  edgeCaseNote?: string;
  isUserUpload?: boolean;
  objectUrl?: string;
  /** Audio/Video real blob duration if uploaded */
  durationSec?: number;
  /** Real decoded waveform envelope (0..1) if computed */
  realWaveform?: number[];
  /** Real decoded spectrogram matrix [cols][rows] (0..1) if computed */
  realSpectrogram?: number[][];
  /** Text content and sentence-level analysis for text modality */
  textContent?: string;
  textStats?: TextAnalysisStats;
  /** Dataset origin label for curated benchmarks */
  datasetOrigin?: string;
  detectors: DetectorScore[];
  evidence: EvidenceItem[];
  metadata: SampleMetadata;
  visual: PortraitVisualConfig;
  audioAnomalies?: AudioAnomaly[];
  audioSeed?: number;
  videoFrames?: VideoFrameMetric[];
  transcript?: string;
  lastEvaluatedAt?: string;
}

export interface BenchmarkMetrics {
  threshold: number;
  total: number;
  tp: number;
  tn: number;
  fp: number;
  fn: number;
  accuracy: number;
  precision: number;
  recall: number;
  f1: number;
  fpr: number;
  auc: number;
  rocPoints: Array<{ fpr: number; tpr: number; threshold: number }>;
  histogram: Array<{
    binLabel: string;
    start: number;
    end: number;
    authenticCount: number;
    manipulatedCount: number;
  }>;
  perModality: Array<{
    modality: Modality;
    total: number;
    correct: number;
    accuracy: number;
    meanConfidence: number;
    avgLatencyMs: number;
  }>;
}

export interface PipelineDetectorHealth {
  id: string;
  name: string;
  version: string;
  modality: string;
  status: 'online' | 'degraded';
  latencyMs: number;
  throughput: string;
  loadPct: number;
}

export interface BackendHealth {
  connected: boolean;
  engineLabel: string;
  models: {
    imageVit: boolean;
    audioWav2Vec2: boolean;
    textHc3: boolean;
  };
  modelIds: {
    image: string;
    audio: string;
    text: string;
  };
  version: string;
  datasetsCount: number;
}

export interface DatasetInfo {
  id: string;
  name: string;
  modality: Modality;
  samplesCount: string;
  license: string;
  description: string;
  modelPaired: string;
  huggingfaceId: string;
  f1Reported: string;
}

export interface ForensicInferenceAdapter {
  mode: 'simulated' | 'remote-api' | 'hybrid-real';
  label: string;
  analyzeFile(file: File, modality: Modality): Promise<ForensicSample>;
  analyzeText(text: string, title?: string): Promise<ForensicSample>;
  rescanSample(sample: ForensicSample): Promise<ForensicSample>;
}

export type AppView = 'overview' | 'analyzer' | 'lab' | 'performance' | 'report';
