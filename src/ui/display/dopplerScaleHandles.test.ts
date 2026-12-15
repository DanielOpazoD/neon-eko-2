import assert from 'node:assert/strict';
import test from 'node:test';
import { DEFAULT_COLOR, type ColorSettings } from '@/simulator/doppler/color/colorDoppler';
import type { SimOutput } from '@/simulator/core/protocol';
import type { SectorMapping } from '@/simulator/renderer/scanConvert';
import type { ImagingModality } from '@/simulator/renderer/types';
import { computeColorBarGeometry } from './colorBarOverlay';
import {
  colorBaselineFromDrag,
  colorScaleFromDrag,
  dopplerScaleCursor,
  formatDopplerDragChip,
  hitTestDopplerScaleControl,
  sectorDepthRulerEdge,
  SPECTRAL_SCALE_COL_PX,
  spectralBaselineFromDrag,
  spectralScaleFromDrag,
  spectralZeroY,
} from './dopplerScaleHandles';

const SECTOR: SectorMapping = {
  apexX: 432,
  apexY: 20,
  pxPerCm: 28,
  depthCm: 16,
  sectorRad: Math.PI / 2,
  invertLR: false,
  width: 864,
  height: 680,
};

function makeHud(overrides: {
  modality?: ImagingModality;
  frozen?: boolean;
  color?: ColorSettings;
  width?: number;
  height?: number;
  sectorH?: number;
  stripKind?: 'spectral' | 'm-mode' | null;
  topValue?: number;
  bottomValue?: number;
}): Pick<SimOutput, 'frozen' | 'acquisition' | 'sector' | 'strip' | 'width' | 'height'> {
  const width = overrides.width ?? 864;
  const height = overrides.height ?? 680;
  const sectorH = overrides.sectorH ?? (overrides.stripKind ? 300 : height);
  const sector: SectorMapping & { x: number; y: number } = {
    ...SECTOR,
    x: 0,
    y: 0,
    width,
    height: sectorH,
  };
  const stripY = sectorH + 2;
  const stripH = Math.max(0, height - stripY - 4);
  const modality = overrides.modality ?? 'pw';
  const color = overrides.color ?? DEFAULT_COLOR;
  return {
    frozen: overrides.frozen ?? false,
    acquisition: overrides.frozen
      ? ({
          modality,
          color,
        } as unknown as SimOutput['acquisition'])
      : undefined,
    width,
    height,
    sector,
    strip: {
      x: 0,
      y: stripY,
      width,
      height: stripH,
      secondsPerColumn: 0.005,
      headColumn: 100,
      columns: width,
      topValue: overrides.topValue ?? 1.0,
      bottomValue: overrides.bottomValue ?? -1.0,
      kind: overrides.stripKind ?? null,
    },
  };
}

test('hitTestDopplerScaleControl distinguishes spectral baseline and right-hand velocity scale', () => {
  const hud = makeHud({ modality: 'pw', stripKind: 'spectral', topValue: 1.0, bottomValue: -1.0 });
  const zY = spectralZeroY(hud.strip);
  const scaleLeft = hud.strip.x + hud.strip.width - SPECTRAL_SCALE_COL_PX;

  // Center of horizontal zero baseline
  const hitBase = hitTestDopplerScaleControl({ x: 300, y: zY + 5 }, hud, 'pw', DEFAULT_COLOR);
  assert.equal(hitBase?.id, 'spectral-baseline');
  assert.equal(dopplerScaleCursor(hitBase), 'ns-resize');

  // Right-hand velocity axis column (even at y = zY, right axis stays scale with no flicker)
  const hitScaleTop = hitTestDopplerScaleControl(
    { x: scaleLeft + 18, y: hud.strip.y + 20 },
    hud,
    'pw',
    DEFAULT_COLOR,
  );
  assert.equal(hitScaleTop?.id, 'spectral-scale');
  assert.equal(dopplerScaleCursor(hitScaleTop), 'ns-resize');

  const hitScaleMid = hitTestDopplerScaleControl(
    { x: scaleLeft + 18, y: zY },
    hud,
    'pw',
    DEFAULT_COLOR,
  );
  assert.equal(hitScaleMid?.id, 'spectral-scale');

  // Empty strip area far from baseline and axis returns null
  assert.equal(
    hitTestDopplerScaleControl({ x: 300, y: zY - 60 }, hud, 'pw', DEFAULT_COLOR),
    null,
  );

  // Above the strip (inside 2D duplex sector) returns null so cursor/gate placement still works
  assert.equal(hitTestDopplerScaleControl({ x: 300, y: 120 }, hud, 'pw', DEFAULT_COLOR), null);

  // Frozen spectral disables both (acquisition-only)
  const frozenHud = makeHud({
    modality: 'pw',
    frozen: true,
    stripKind: 'spectral',
    topValue: 1.0,
    bottomValue: -1.0,
  });
  assert.equal(hitTestDopplerScaleControl({ x: 300, y: zY }, frozenHud, 'pw', DEFAULT_COLOR), null);
  assert.equal(
    hitTestDopplerScaleControl({ x: scaleLeft + 18, y: zY }, frozenHud, 'pw', DEFAULT_COLOR),
    null,
  );
});

test('hitTestDopplerScaleControl tracks shifted spectral baseline accurately', () => {
  // Baseline shifted down (+0.5 m/s on ±1.0 m/s scale -> topValue 1.5, bottomValue -0.5 -> 75% down)
  const hud = makeHud({ modality: 'cw', stripKind: 'spectral', topValue: 1.5, bottomValue: -0.5 });
  const zY = spectralZeroY(hud.strip);
  assert.ok(Math.abs(zY - (hud.strip.y + 0.75 * hud.strip.height)) < 1e-6);

  // Old midline no longer hits baseline; shifted zeroY does
  assert.equal(
    hitTestDopplerScaleControl(
      { x: 250, y: hud.strip.y + 0.5 * hud.strip.height },
      hud,
      'cw',
      DEFAULT_COLOR,
    ),
    null,
  );
  assert.equal(
    hitTestDopplerScaleControl({ x: 250, y: zY }, hud, 'cw', DEFAULT_COLOR)?.id,
    'spectral-baseline',
  );
});

test('hitTestDopplerScaleControl hits vertical Color bar baseline & scale live, and baseline-only frozen', () => {
  const hud = makeHud({ modality: 'color', color: DEFAULT_COLOR });
  const { rightX, inward } = sectorDepthRulerEdge(hud.sector, hud.width);
  const g = computeColorBarGeometry(
    'color',
    DEFAULT_COLOR,
    hud.sector,
    hud.width,
    hud.sector.height,
    rightX,
    inward,
    0,
  );
  assert.equal(g.horizontal, false);

  // Zero line hits color-baseline
  const hitBase = hitTestDopplerScaleControl(
    { x: g.bx + g.bw / 2, y: g.yZero },
    hud,
    'color',
    DEFAULT_COLOR,
  );
  assert.equal(hitBase?.id, 'color-baseline');
  assert.equal(hitBase?.horizontal, false);
  assert.equal(dopplerScaleCursor(hitBase), 'ns-resize');

  // Top/bottom scale labels & bar extremes hit color-scale live
  const hitTop = hitTestDopplerScaleControl(
    { x: g.bx - 20, y: g.by + 5 },
    hud,
    'color',
    DEFAULT_COLOR,
  );
  assert.equal(hitTop?.id, 'color-scale');

  const hitBot = hitTestDopplerScaleControl(
    { x: g.bx + 4, y: g.by + g.bh - 6 },
    hud,
    'color',
    DEFAULT_COLOR,
  );
  assert.equal(hitBot?.id, 'color-scale');

  // Center of sector (far left of Color bar) returns null so Color ROI box remains untouched
  assert.equal(hitTestDopplerScaleControl({ x: 432, y: 240 }, hud, 'color', DEFAULT_COLOR), null);

  // Frozen Color bar: baseline still draggable (postprocess), scale label locked
  const frozenHud = makeHud({ modality: 'color', frozen: true, color: DEFAULT_COLOR });
  assert.equal(
    hitTestDopplerScaleControl({ x: g.bx + 4, y: g.yZero }, frozenHud, 'color', DEFAULT_COLOR)?.id,
    'color-baseline',
  );
  assert.equal(
    hitTestDopplerScaleControl({ x: g.bx - 28, y: g.by + 5 }, frozenHud, 'color', DEFAULT_COLOR),
    null,
  );
});

test('hitTestDopplerScaleControl supports compact horizontal CMM color bar', () => {
  const hud = makeHud({
    modality: 'cmm',
    stripKind: 'm-mode',
    width: 320,
    height: 360,
    sectorH: 148,
    color: DEFAULT_COLOR,
  });
  const { rightX, inward } = sectorDepthRulerEdge(hud.sector, hud.width);
  const g = computeColorBarGeometry(
    'cmm',
    DEFAULT_COLOR,
    hud.sector,
    hud.width,
    hud.sector.height,
    rightX,
    inward,
    112,
  );
  assert.equal(g.horizontal, true);
  const zeroX = g.bx + g.bw * (-g.vBot / (2 * g.scale));

  const hitBase = hitTestDopplerScaleControl(
    { x: zeroX, y: g.by + g.bh / 2 },
    hud,
    'cmm',
    DEFAULT_COLOR,
    112,
  );
  assert.equal(hitBase?.id, 'color-baseline');
  assert.equal(hitBase?.horizontal, true);
  assert.equal(dopplerScaleCursor(hitBase), 'ew-resize');

  const hitScale = hitTestDopplerScaleControl(
    { x: g.bx + g.bw - 3, y: g.by + g.bh / 2 },
    hud,
    'cmm',
    DEFAULT_COLOR,
    112,
  );
  assert.equal(hitScale?.id, 'color-scale');
  assert.equal(hitScale?.horizontal, true);
});

test('spectralBaselineFromDrag tracks pointer 1:1 and clamps within ±80% of scale', () => {
  // Dragging down 25% of strip height shifts baseline by +0.5 * scale (moves zeroY down by 25%)
  assert.equal(spectralBaselineFromDrag('pw', 0, 50, 200, 1.0), 0.5);
  assert.equal(spectralBaselineFromDrag('pw', 0, -50, 200, 1.0), -0.5);
  // Clamps to ±80% of scale
  assert.equal(spectralBaselineFromDrag('pw', 0, 200, 200, 1.0), 0.8);
  assert.equal(spectralBaselineFromDrag('pw', 0, -200, 200, 1.0), -0.8);
  // TDI precision 0.01 m/s (1 cm/s)
  assert.equal(spectralBaselineFromDrag('tdi', 0, 20, 200, 0.2), 0.04);
  // CW precision 0.05 m/s
  assert.equal(spectralBaselineFromDrag('cw', 0, 25, 200, 6.0), 1.5);
});

test('spectralScaleFromDrag scales smoothly up/down, obeys PRF/HPRF limits, and clamps baseline', () => {
  // Dragging UP (dy < 0) doubles scale per 110 px; dragging DOWN halves it
  const up = spectralScaleFromDrag('pw', 1.0, 0.6, -110, 2.5, false);
  assert.equal(up.scaleMps, 2.0);
  assert.equal(up.baselineShiftMps, 0.6);

  // Dragging DOWN shrinks scale and clamps baseline into ±80% of the new scale
  const down = spectralScaleFromDrag('pw', 1.0, 0.7, 110, 2.5, false);
  assert.equal(down.scaleMps, 0.5);
  assert.equal(down.baselineShiftMps, 0.4);

  // Depth-limited PRF ceiling is reached cleanly without snapping below ceiling
  const capped = spectralScaleFromDrag('pw', 0.5, 0, -180, 0.67, false);
  assert.equal(capped.scaleMps, 0.67);

  // HPRF lifts PW ceiling up to 3.2 m/s (bounded by maxScaleMps)
  const hprf = spectralScaleFromDrag('pw', 1.5, 0, -200, 3.0, true);
  assert.equal(hprf.scaleMps, 3.0);

  // CW is not depth-PRF limited and spans [0.3, 7.0] m/s
  const cwMax = spectralScaleFromDrag('cw', 4.0, 0, -220, 0.8, false);
  assert.equal(cwMax.scaleMps, 7.0);
});

test('colorBaselineFromDrag matches vertical and horizontal color bar geometry 1:1', () => {
  // Vertical bar: dragging DOWN (+dy) increases baselineShiftMps -> pushes yZero DOWN by exact dy
  const bDown = colorBaselineFromDrag(0, 25, 100, 0.68, false);
  assert.equal(bDown, 0.34);
  // Verify exact pixel alignment with computeColorBarGeometry formula: zeroFrac = (baseline + scale)/(2*scale)
  const zeroFrac = (bDown + 0.68) / (2 * 0.68);
  assert.ok(Math.abs(zeroFrac - 0.75) < 1e-6);

  // Clamped to ±80% of 0.68 = ±0.54
  assert.equal(colorBaselineFromDrag(0, 120, 100, 0.68, false), 0.54);
  assert.equal(colorBaselineFromDrag(0, -120, 100, 0.68, false), -0.54);

  // Horizontal bar: dragging RIGHT (+dx) moves zeroX RIGHT -> decreases baselineShiftMps!
  const bRight = colorBaselineFromDrag(0, 25, 100, 0.68, true);
  assert.equal(bRight, -0.34);
  // Verify horizontal zeroX formula: -vBot/(2*scale) = (scale - baseline)/(2*scale) = 0.75
  const hFrac = (0.68 - bRight) / (2 * 0.68);
  assert.ok(Math.abs(hFrac - 0.75) < 1e-6);
});

test('colorScaleFromDrag adjusts Nyquist smoothly and clamps baseline cleanly', () => {
  // Dragging UP (-90 px) doubles scale, capped by maxScaleMps
  const up = colorScaleFromDrag(0.5, 0.3, -90, 0.9, false);
  assert.equal(up.scaleMps, 0.9);
  assert.equal(up.baselineShiftMps, 0.3);

  // Dragging DOWN (+90 px) halves scale and clamps baseline to ±80%
  const down = colorScaleFromDrag(0.68, 0.5, 90, 1.2, false);
  assert.equal(down.scaleMps, 0.34);
  assert.equal(down.baselineShiftMps, 0.27);

  // Clamped to minimum 0.15 m/s
  const min = colorScaleFromDrag(0.68, 0.5, 400, 1.2, false);
  assert.equal(min.scaleMps, 0.15);
  assert.equal(min.baselineShiftMps, 0.12);

  // Horizontal drag RIGHT (+90 px) doubles scale
  const hUp = colorScaleFromDrag(0.4, 0, 90, 1.2, true);
  assert.equal(hUp.scaleMps, 0.8);
});

test('formatDopplerDragChip renders concise clinical units per modality', () => {
  assert.equal(formatDopplerDragChip('color-scale', 'color', 0.42, 0), 'Nyquist ±0.42 m/s');
  assert.equal(formatDopplerDragChip('color-baseline', 'cmm', 0.68, -0.25), 'Base −0.25 m/s');
  assert.equal(formatDopplerDragChip('spectral-scale', 'pw', 1.4, 0), 'Escala ±140 cm/s');
  assert.equal(formatDopplerDragChip('spectral-baseline', 'pw', 1.0, 0.35), 'Base +35 cm/s');
  assert.equal(formatDopplerDragChip('spectral-scale', 'cw', 4.5, 0), 'Escala ±4.50 m/s');
  assert.equal(formatDopplerDragChip('spectral-baseline', 'cw', 6.0, -1.2), 'Base −1.20 m/s');
});
