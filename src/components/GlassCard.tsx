import React, { useRef } from 'react';

interface GlassCardProps extends React.HTMLAttributes<HTMLDivElement> {
  accent?: 'none' | 'cyan' | 'authentic' | 'amber' | 'crimson';
  innerClassName?: string;
}

/**
 * Obsidian Liquid Glass card with dynamic cursor-tracking specular glare.
 */
export const GlassCard: React.FC<GlassCardProps> = ({
  accent = 'none',
  className = '',
  innerClassName = '',
  children,
  onPointerMove,
  onPointerLeave,
  ...rest
}) => {
  const cardRef = useRef<HTMLDivElement>(null);

  const handlePointerMove = (e: React.PointerEvent<HTMLDivElement>) => {
    const el = cardRef.current;
    if (el) {
      const rect = el.getBoundingClientRect();
      el.style.setProperty('--mx', `${e.clientX - rect.left}px`);
      el.style.setProperty('--my', `${e.clientY - rect.top}px`);
      el.style.setProperty('--glare-opacity', '1');
    }
    onPointerMove?.(e);
  };

  const handlePointerLeave = (e: React.PointerEvent<HTMLDivElement>) => {
    const el = cardRef.current;
    if (el) {
      el.style.setProperty('--glare-opacity', '0');
    }
    onPointerLeave?.(e);
  };

  const accentClass = accent !== 'none' ? `glass-card-accent-${accent}` : '';

  return (
    <div
      ref={cardRef}
      className={`glass-card ${accentClass} ${className}`.trim()}
      onPointerMove={handlePointerMove}
      onPointerLeave={handlePointerLeave}
      {...rest}
    >
      <div className={`glass-card-inner ${innerClassName}`.trim()}>{children}</div>
    </div>
  );
};
