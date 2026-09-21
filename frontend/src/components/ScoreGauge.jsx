import React from 'react';

const GAUGE_COLORS = ['#F87171', '#FB923C', '#FBBF24', '#A3E635', '#4ADE80'];

function polarPoint(cx, cy, r, gaugeAngle) {
  const theta = ((180 - gaugeAngle) * Math.PI) / 180;
  return { x: cx + r * Math.cos(theta), y: cy - r * Math.sin(theta) };
}

function annularSectorPath(cx, cy, rOuter, rInner, g1, g2) {
  const o1 = polarPoint(cx, cy, rOuter, g1);
  const o2 = polarPoint(cx, cy, rOuter, g2);
  const i2 = polarPoint(cx, cy, rInner, g2);
  const i1 = polarPoint(cx, cy, rInner, g1);
  return `M ${o1.x} ${o1.y} A ${rOuter} ${rOuter} 0 0 1 ${o2.x} ${o2.y} ` +
         `L ${i2.x} ${i2.y} A ${rInner} ${rInner} 0 0 0 ${i1.x} ${i1.y} Z`;
}

export function ScoreGauge({ value, size = 150 }) {
  const width = size;
  const height = size * 0.6;
  const cx = width / 2;
  const cy = height - size * 0.05;
  const rOuter = size / 2 - 6;
  const rInner = rOuter - Math.max(9, size * 0.16);
  const pct = Math.max(0, Math.min(100, value ?? 0)) / 100;
  const needleAngle = pct * 180;
  const gapDeg = 3;
  const segSpan = 180 / GAUGE_COLORS.length;
  const tip = polarPoint(cx, cy, rInner - 4, needleAngle);
  const pivotR = Math.max(7, size * 0.09);

  return (
    <div className="gauge" style={{ width }}>
      <svg width={width} height={height} viewBox={`0 0 ${width} ${height}`}>
        {GAUGE_COLORS.map((c, i) => {
          const g1 = i * segSpan + (i === 0 ? 0 : gapDeg / 2);
          const g2 = (i + 1) * segSpan - (i === GAUGE_COLORS.length - 1 ? 0 : gapDeg / 2);
          return <path key={i} d={annularSectorPath(cx, cy, rOuter, rInner, g1, g2)} fill={c} />;
        })}
        <line x1={cx} y1={cy} x2={tip.x} y2={tip.y}
              stroke="var(--text-primary)" strokeWidth={Math.max(3, size * 0.035)}
              strokeLinecap="round"
              style={{ transition: 'x2 .9s cubic-bezier(.2,.7,.3,1), y2 .9s cubic-bezier(.2,.7,.3,1)' }} />
        <circle cx={cx} cy={cy} r={pivotR} fill="var(--surface-card)"
                stroke="var(--text-primary)" strokeWidth={Math.max(2, size * 0.022)} />
        <circle cx={cx} cy={cy} r={pivotR * 0.42} fill="var(--primary)" />
      </svg>
      <div className="gaugelabels">
        <span className="lo">0</span>
        <span className="hi">100</span>
      </div>
    </div>
  );
}
