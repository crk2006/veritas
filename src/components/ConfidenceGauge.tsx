import React from 'react';
import { ShieldCheck, AlertTriangle, ShieldAlert } from 'lucide-react';
import { VerdictLabel } from '../types/forensics';

interface ConfidenceGaugeProps {
  syntheticProb: number; // 0..1
  uncertaintyBand: number; // +/- %
  confidenceDisplay: number; // 0..100
  verdictLabel: VerdictLabel;
  tone: 'authentic' | 'amber' | 'crimson';
  threshold: number;
}

/**
 * Hero glossy Refractive Confidence Gauge (optical aperture SVG lens ring).
 */
export const ConfidenceGauge: React.FC<ConfidenceGaugeProps> = ({
  syntheticProb,
  uncertaintyBand,
  confidenceDisplay,
  verdictLabel,
  tone,
  threshold,
}) => {
  const size = 166;
  const cx = size / 2;
  const cy = size / 2;
  const r = 64;
  const circumference = 2 * Math.PI * r;
  const value = Math.min(0.99, Math.max(0.01, confidenceDisplay / 100));
  const strokeDashoffset = circumference * (1 - value);

  const color =
    tone === 'authentic' ? '#2ce59b' : tone === 'amber' ? '#ffb347' : '#ff3b6b';
  const glowColor =
    tone === 'authentic'
      ? 'rgba(44,229,155,0.45)'
      : tone === 'amber'
        ? 'rgba(255,179,71,0.45)'
        : 'rgba(255,59,107,0.5)';

  // Uncertainty arc band length
  const bandStroke = Math.min(circumference * 0.25, (uncertaintyBand / 100) * 2 * circumference);
  const bandOffset = strokeDashoffset - bandStroke / 2;

  const Icon =
    tone === 'authentic' ? ShieldCheck : tone === 'amber' ? AlertTriangle : ShieldAlert;

  return (
    <div style={{ display: 'flex', flexDirection: 'column', alignItems: 'center', gap: 12 }}>
      <div style={{ position: 'relative', width: size, height: size }}>
        <svg
          width={size}
          height={size}
          viewBox={`0 0 ${size} ${size}`}
          role="img"
          aria-label={`Verdict confidence ${confidenceDisplay} percent, ${verdictLabel}, plus or minus ${uncertaintyBand} percent`}
        >
          <defs>
            <radialGradient id="lensCavity" cx="35%" cy="30%" r="70%">
              <stop offset="0%" stopColor="rgba(255,255,255,0.13)" />
              <stop offset="48%" stopColor="rgba(16,22,34,0.85)" />
              <stop offset="100%" stopColor="rgba(5,7,12,0.96)" />
            </radialGradient>
            <filter id="ringGlow" x="-30%" y="-30%" width="160%" height="160%">
              <feGaussianBlur stdDeviation="3.5" result="blur" />
              <feMerge>
                <feMergeNode in="blur" />
                <feMergeNode in="SourceGraphic" />
              </feMerge>
            </filter>
          </defs>

          {/* Outer optical dial ticks */}
          {Array.from({ length: 36 }, (_, i) => {
            const angle = (i * 10 * Math.PI) / 180;
            const inner = i % 3 === 0 ? 73 : 76;
            const outer = 80;
            return (
              <line
                key={i}
                x1={cx + Math.cos(angle) * inner}
                y1={cy + Math.sin(angle) * inner}
                x2={cx + Math.cos(angle) * outer}
                y2={cy + Math.sin(angle) * outer}
                stroke={i % 9 === 0 ? 'rgba(242,245,250,0.45)' : 'rgba(255,255,255,0.14)'}
                strokeWidth={i % 9 === 0 ? 1.5 : 1}
              />
            );
          })}

          {/* Inner refractive glass lens cavity */}
          <circle
            cx={cx}
            cy={cy}
            r={55}
            fill="url(#lensCavity)"
            stroke="rgba(255,255,255,0.14)"
            strokeWidth="1"
          />

          {/* Track ring */}
          <circle
            cx={cx}
            cy={cy}
            r={r}
            fill="none"
            stroke="rgba(255,255,255,0.09)"
            strokeWidth="8"
          />

          {/* Uncertainty band halo */}
          <circle
            cx={cx}
            cy={cy}
            r={r}
            fill="none"
            stroke={color}
            strokeOpacity="0.22"
            strokeWidth="12"
            strokeDasharray={`${bandStroke} ${circumference}`}
            strokeDashoffset={bandOffset}
            transform={`rotate(-90 ${cx} ${cy})`}
          />

          {/* Active confidence arc */}
          <circle
            cx={cx}
            cy={cy}
            r={r}
            fill="none"
            stroke={color}
            strokeWidth="8"
            strokeLinecap="round"
            strokeDasharray={circumference}
            strokeDashoffset={strokeDashoffset}
            transform={`rotate(-90 ${cx} ${cy})`}
            filter="url(#ringGlow)"
            style={{ transition: 'stroke-dashoffset 520ms cubic-bezier(0.22, 1, 0.36, 1), stroke 260ms ease' }}
          />
        </svg>

        {/* Center readout */}
        <div
          style={{
            position: 'absolute',
            inset: 0,
            display: 'flex',
            flexDirection: 'column',
            alignItems: 'center',
            justifyContent: 'center',
            textAlign: 'center',
            pointerEvents: 'none',
          }}
        >
          <span
            className="mono"
            style={{
              fontSize: 32,
              fontWeight: 600,
              lineHeight: 1,
              color: '#f2f5fa',
              textShadow: `0 0 22px ${glowColor}`,
            }}
          >
            {confidenceDisplay}%
          </span>
          <span className="mono" style={{ fontSize: 10.5, color: '#9aa6ba', marginTop: 4 }}>
            ±{uncertaintyBand.toFixed(1)}% CI
          </span>
          <span
            className="mono"
            style={{ fontSize: 9.5, color: '#738096', marginTop: 2, letterSpacing: '0.06em' }}
          >
            SYNTH {(syntheticProb * 100).toFixed(0)}%
          </span>
        </div>
      </div>

      <div style={{ display: 'flex', flexDirection: 'column', alignItems: 'center', gap: 5 }}>
        <span className={`verdict-chip verdict-${tone}`} style={{ fontSize: 12, padding: '6px 14px' }}>
          <Icon size={14} aria-hidden="true" />
          <span>{verdictLabel}</span>
        </span>
        <span className="mono muted" style={{ fontSize: 11 }}>
          Decision threshold: {(threshold * 100).toFixed(0)}% synthetic cutoff
        </span>
      </div>
    </div>
  );
};
