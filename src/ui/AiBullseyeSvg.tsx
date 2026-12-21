import { strainColorRgb } from '@/simulator/ai/echoStrainFlow';

const CX = 132;
const CY = 132;
const R = 112;
const R_CAP = R * 0.20;
const R_AP = R * 0.50;
const R_MID = R * 0.76;
const R_BAS = R;

interface WedgeGeom {
  id: number;
  d: string;
  tx: number;
  ty: number;
  val: number | undefined;
}

function annularArcPath(rIn: number, rOut: number, a0: number, a1: number): string {
  const x0o = CX + Math.cos(a0) * rOut;
  const y0o = CY + Math.sin(a0) * rOut;
  const x1o = CX + Math.cos(a1) * rOut;
  const y1o = CY + Math.sin(a1) * rOut;
  const x1i = CX + Math.cos(a1) * rIn;
  const y1i = CY + Math.sin(a1) * rIn;
  const x0i = CX + Math.cos(a0) * rIn;
  const y0i = CY + Math.sin(a0) * rIn;
  const largeArc = a1 - a0 > Math.PI ? 1 : 0;
  return [
    `M ${x0o.toFixed(2)} ${y0o.toFixed(2)}`,
    `A ${rOut.toFixed(2)} ${rOut.toFixed(2)} 0 ${largeArc} 1 ${x1o.toFixed(2)} ${y1o.toFixed(2)}`,
    `L ${x1i.toFixed(2)} ${y1i.toFixed(2)}`,
    `A ${rIn.toFixed(2)} ${rIn.toFixed(2)} 0 ${largeArc} 0 ${x0i.toFixed(2)} ${y0i.toFixed(2)}`,
    'Z',
  ].join(' ');
}

/**
 * Compute crisp ASE/EACVI AHA-17 bull's-eye geometry at `R = 112 px` with text centers
 * strictly placed at `0.88R` (basal), `0.63R` (mid), and `0.35R` (apical) so 12 px labels
 * have generous clearance without ever overlapping. Segment 17 stays a neutral center cap.
 */
export function buildBullseyeWedges(segments: Readonly<Record<number, number>>): WedgeGeom[] {
  const out: WedgeGeom[] = [];
  const sixStep = Math.PI / 3;
  const basalOrder = [1, 2, 3, 4, 5, 6] as const;
  const midOrder = [7, 8, 9, 10, 11, 12] as const;

  for (let i = 0; i < 6; i++) {
    const center = -Math.PI / 2 - i * sixStep;
    const a0 = center - sixStep / 2;
    const a1 = center + sixStep / 2;
    const bId = basalOrder[i]!;
    const mId = midOrder[i]!;
    out.push({
      id: bId,
      d: annularArcPath(R_MID, R_BAS, a0, a1),
      tx: CX + Math.cos(center) * (R * 0.88),
      ty: CY + Math.sin(center) * (R * 0.88),
      val: segments[bId],
    });
    out.push({
      id: mId,
      d: annularArcPath(R_AP, R_MID, a0, a1),
      tx: CX + Math.cos(center) * (R * 0.63),
      ty: CY + Math.sin(center) * (R * 0.63),
      val: segments[mId],
    });
  }

  const fourStep = Math.PI / 2;
  const apicalOrder = [13, 14, 15, 16] as const;
  for (let i = 0; i < 4; i++) {
    const center = -Math.PI / 2 - i * fourStep;
    const a0 = center - fourStep / 2;
    const a1 = center + fourStep / 2;
    const aId = apicalOrder[i]!;
    out.push({
      id: aId,
      d: annularArcPath(R_CAP, R_AP, a0, a1),
      tx: CX + Math.cos(center) * (R * 0.35),
      ty: CY + Math.sin(center) * (R * 0.35),
      val: segments[aId],
    });
  }

  return out;
}

/** High-resolution vector SVG AHA-17 strain polar map (`R = 112 px`, 12 px readable numbers, print-ready) with optional ASE/EACVI color scale legend. */
export function AiBullseyeSvg({
  segments,
  size = 224,
  showLegend = true,
}: {
  segments: Readonly<Record<number, number>>;
  size?: number;
  showLegend?: boolean;
}) {
  const wedges = buildBullseyeWedges(segments);
  const svg = (
    <svg
      className="cr-ai-bullseye"
      viewBox="-16 -6 296 276"
      width={size}
      height={Math.round((size * 276) / 296)}
      role="img"
      aria-label="Mapa polar AHA 17 de strain longitudinal"
    >
      {wedges.map((w) => {
        const hasVal = w.val !== undefined && Number.isFinite(w.val);
        let fill = '#e2e8f0';
        let textColor = '#0f172a';
        if (hasVal) {
          const [r, g, b] = strainColorRgb(w.val!);
          fill = `rgb(${r}, ${g}, ${b})`;
          textColor = w.val! <= -12.5 ? '#ffffff' : '#0f172a';
        }
        const label = hasVal ? String(Math.round(w.val!)) : '';
        return (
          <g key={w.id} data-aha-seg={w.id}>
            <path d={w.d} fill={fill} stroke="#0f172a" strokeWidth={1.35} />
            {label && (
              <text
                x={w.tx.toFixed(1)}
                y={w.ty.toFixed(1)}
                textAnchor="middle"
                dominantBaseline="central"
                fill={textColor}
                fontSize={12}
                fontWeight={650}
                fontFamily="ui-monospace, SFMono-Regular, Menlo, monospace"
              >
                {label}
              </text>
            )}
          </g>
        );
      })}
      {/* Segment 17 neutral apical cap per ASE/EACVI 2015 */}
      <circle cx={CX} cy={CY} r={R_CAP} fill="#f1f5f9" stroke="#0f172a" strokeWidth={1.35} />
      <text
        x={CX}
        y={CY}
        textAnchor="middle"
        dominantBaseline="central"
        fill="#64748b"
        fontSize={10}
        fontWeight={600}
        fontFamily="ui-monospace, SFMono-Regular, Menlo, monospace"
      >
        17
      </text>
      {/* Orientation markers */}
      <text className="cr-ai-axis-label" x={CX} y={10} textAnchor="middle" fill="var(--muted, #64748b)" fontSize={10.5} fontWeight={600}>
        ANT
      </text>
      <text className="cr-ai-axis-label" x={CX} y={258} textAnchor="middle" fill="var(--muted, #64748b)" fontSize={10.5} fontWeight={600}>
        INF
      </text>
      <text className="cr-ai-axis-label" x={3} y={CY} textAnchor="middle" dominantBaseline="central" fill="var(--muted, #64748b)" fontSize={10.5} fontWeight={600}>
        SEP
      </text>
      <text className="cr-ai-axis-label" x={261} y={CY} textAnchor="middle" dominantBaseline="central" fill="var(--muted, #64748b)" fontSize={10.5} fontWeight={600}>
        LAT
      </text>
    </svg>
  );

  if (!showLegend) return svg;

  return (
    <div className="cr-ai-polar-figure" style={{ width: size }}>
      {svg}
      <div className="cr-ai-color-legend" aria-label="Escala de color de strain longitudinal">
        <div className="cr-ai-color-bar" />
        <div className="cr-ai-color-ticks">
          <span>≤ −18 %</span>
          <span>−10 %</span>
          <span>0 %</span>
          <span>+6 %</span>
        </div>
      </div>
    </div>
  );
}
