import assert from 'node:assert/strict';
import { describe, it } from 'node:test';
import { createElement } from 'react';
import { renderToStaticMarkup } from 'react-dom/server';
import { useSimStore } from '@/app/store';
import { DEFAULT_COLOR } from '@/simulator/doppler/color/colorDoppler';
import {
  PW_HPRF_MAX_SCALE_MPS,
  spectralDefaultsFor,
  spectralRange,
  type SpectralModality,
} from '@/simulator/doppler/spectral/spectrum';
import type { SectorMapping } from '@/simulator/renderer/scanConvert';
import type { ImagingModality } from '@/simulator/renderer/types';
import { computeColorBarGeometry } from './display/colorBarOverlay';
import { ImageQuickBar, ImageQuickBarView } from './ImageQuickBar';
import {
  cycleSweepSpeed,
  nudgeActiveGain,
  quickBarGroupFor,
  quickBarHasSweep,
  stepActiveGain,
  stepColorBaseline,
  stepColorScale,
  stepSpectralBaseline,
  stepSpectralScale,
  toggleHdZoom,
} from './imageQuickBarModel';

describe('contextual ImageQuickBar modality stepping & clamping', () => {
  it('maps each modality to its clinical quick-bar control family', () => {
    assert.equal(quickBarGroupFor('2d'), 'bmode');
    assert.equal(quickBarGroupFor('m-mode'), 'bmode');
    assert.equal(quickBarGroupFor('color'), 'color');
    assert.equal(quickBarGroupFor('cmm'), 'color');
    assert.equal(quickBarGroupFor('pw'), 'spectral');
    assert.equal(quickBarGroupFor('cw'), 'spectral');
    assert.equal(quickBarGroupFor('tdi'), 'spectral');
  });

  it('steps Color Nyquist scale within depth limit and clamps baseline shift symmetrically', () => {
    const down = stepColorScale(0.6, 0.45, 0.8, -1);
    assert.equal(down.scaleMps, 0.55);
    assert.equal(down.baselineShiftMps, 0.44);

    const capped = stepColorScale(0.7, 0, 0.72, 1);
    assert.equal(capped.scaleMps, 0.72);

    assert.equal(stepColorBaseline(0.5, 0.38, 1), 0.4);
    assert.equal(stepColorBaseline(0.5, -0.38, -1), -0.4);
  });

  it('steps PW, CW, and TDI velocity scales & baselines with clinical step sizes', () => {
    const pw = stepSpectralScale('pw', 0.9, -0.7, 0.95, -1);
    assert.equal(pw.scaleMps, 0.8);
    assert.equal(pw.baselineShiftMps, -0.64);

    const cw = stepSpectralScale('cw', 3.0, 0, 10, 1);
    assert.equal(cw.scaleMps, 3.5);
    assert.equal(stepSpectralBaseline('cw', 3.0, 0, -1), -0.4);

    const tdi = stepSpectralScale('tdi', 0.2, 0, 0.5, 1);
    assert.equal(tdi.scaleMps, 0.24);
    assert.equal(stepSpectralBaseline('tdi', 0.2, 0, -1), -0.02);
  });

  it('raises PW HPRF scale above 2.5 m/s up to PW_HPRF_MAX_SCALE_MPS instead of clamping down to 2.5', () => {
    // Without HPRF: PW caps at SPECTRAL_SCALE_RANGE.pw.max (2.5 m/s)
    assert.equal(stepSpectralScale('pw', 2.5, 0, 3.2, 1, false).scaleMps, 2.5);
    // With HPRF: stepping up from 2.5 and 2.8 raises scale up to min(PW_HPRF_MAX_SCALE_MPS, maxScaleMps)
    assert.equal(stepSpectralScale('pw', 2.5, 0, 3.2, 1, true).scaleMps, 2.6);
    assert.equal(stepSpectralScale('pw', 2.8, 0, 3.0, 1, true).scaleMps, 2.9);
    assert.equal(stepSpectralScale('pw', 3.0, 0, 3.0, 1, true).scaleMps, 3.0);
    assert.equal(stepSpectralScale('pw', 3.2, 0, 4.0, 1, true).scaleMps, PW_HPRF_MAX_SCALE_MPS);
    // TDI never uses PW HPRF cap even if hprf flag is passed
    assert.equal(stepSpectralScale('tdi', 0.4, 0, 3.2, 1, true).scaleMps, 0.4);

    // End-to-end through ImageQuickBarView: clicking + in PW HPRF at 2.5 m/s steps UP to 2.6 m/s
    const collectButtons = (
      node: unknown,
      out: Array<{ label: string; onClick: () => void }> = [],
    ) => {
      if (!node || typeof node !== 'object') return out;
      if (Array.isArray(node)) {
        for (const child of node) collectButtons(child, out);
        return out;
      }
      const el = node as { type?: unknown; props?: Record<string, unknown> };
      if (typeof el.type === 'function') return collectButtons((el.type as (p: unknown) => unknown)(el.props), out);
      if (el.type === 'button' && el.props) {
        out.push({ label: String(el.props['aria-label'] ?? ''), onClick: el.props.onClick as () => void });
      }
      if (el.props?.children) collectButtons(el.props.children, out);
      return out;
    };

    const original = useSimStore.getState();
    try {
      useSimStore.setState({
        ...original,
        modality: 'pw',
        frozen: false,
        gateDepthCm: 6,
        spectral: { ...spectralDefaultsFor('pw'), hprf: true, scaleMps: 2.5, baselineShiftMps: 0 },
      });
      const moreBtn = collectButtons(ImageQuickBarView({ s: useSimStore.getState() })).find(
        (b) => b.label === 'Subir escala espectral',
      )!;
      moreBtn.onClick();
      assert.equal(useSimStore.getState().spectral.scaleMps, 2.6);
    } finally {
      useSimStore.setState(original);
    }
  });

  it('toggles 1-click HD Write-Zoom cleanly between 1× and 2×', () => {
    assert.equal(toggleHdZoom(1), 2);
    assert.equal(toggleHdZoom(1.04), 2);
    assert.equal(toggleHdZoom(1.5), 1);
    assert.equal(toggleHdZoom(2), 1);
  });

  it('puts the sweep chip on every strip mode (PW, CW, TDI, M-mode, CMM), not on 2D or Color', () => {
    for (const m of ['pw', 'cw', 'tdi', 'm-mode', 'cmm'] as const) assert.equal(quickBarHasSweep(m), true, m);
    for (const m of ['2d', 'color'] as const) assert.equal(quickBarHasSweep(m), false, m);
  });

  it('cycles strip sweep speed through 25 -> 50 -> 100 -> 25 mm/s', () => {
    assert.equal(cycleSweepSpeed(25), 50);
    assert.equal(cycleSweepSpeed(50), 100);
    assert.equal(cycleSweepSpeed(100), 25);
  });

  it('steps the gain of the active mode only, each within its own limit', () => {
    const expected: Record<ImagingModality, 'settings' | 'color' | 'spectral'> = {
      '2d': 'settings',
      'm-mode': 'settings',
      color: 'color',
      cmm: 'color',
      pw: 'spectral',
      cw: 'spectral',
      tdi: 'spectral',
    };
    for (const [modality, target] of Object.entries(expected) as [ImagingModality, string][]) {
      const calls: [string, number][] = [];
      nudgeActiveGain(
        {
          modality,
          settings: { gainDb: 4 },
          color: { gainDb: -6 },
          spectral: { gainDb: 10 },
          setSettings: (p) => calls.push(['settings', p.gainDb]),
          setColor: (p) => calls.push(['color', p.gainDb]),
          setSpectral: (p) => calls.push(['spectral', p.gainDb]),
        },
        1,
      );
      const before = target === 'settings' ? 4 : target === 'color' ? -6 : 10;
      assert.deepEqual(calls, [[target, before + 2]], modality);
    }
  });

  it('clamps 2D gain at ±30 dB and colour and spectral gain at ±20 dB', () => {
    const st = (modality: ImagingModality, g: number) => ({
      modality,
      settings: { gainDb: g },
      color: { gainDb: g },
      spectral: { gainDb: g },
    });
    assert.equal(stepActiveGain(st('2d', 29), 1).gainDb, 30);
    assert.equal(stepActiveGain(st('2d', 22), 1).gainDb, 24);
    assert.equal(stepActiveGain(st('m-mode', -29), -1).gainDb, -30);
    assert.equal(stepActiveGain(st('color', 19), 1).gainDb, 20);
    assert.equal(stepActiveGain(st('cmm', -20), -1).gainDb, -20);
    assert.equal(stepActiveGain(st('pw', 20), 1).gainDb, 20);
    assert.equal(stepActiveGain(st('tdi', -19), -1).gainDb, -20);
    assert.equal(stepActiveGain(st('cw', 0), -1).gainDb, -2);
  });

  it('wires Doppler baseline buttons coherently so «Bajar» (↓) increases yZero/zeroY and «Subir» (↑) decreases them', () => {
    const extractText = (node: unknown): string => {
      if (typeof node === 'string' || typeof node === 'number') return String(node);
      if (Array.isArray(node)) return node.map(extractText).join('');
      if (node && typeof node === 'object' && 'props' in node) {
        return extractText((node as { props?: { children?: unknown } }).props?.children);
      }
      return '';
    };
    const collectButtons = (
      node: unknown,
      out: Array<{ label: string; tip: string; text: string; onClick: () => void }> = [],
    ) => {
      if (!node || typeof node !== 'object') return out;
      if (Array.isArray(node)) {
        for (const child of node) collectButtons(child, out);
        return out;
      }
      const el = node as { type?: unknown; props?: Record<string, unknown> };
      if (typeof el.type === 'function') {
        return collectButtons((el.type as (p: unknown) => unknown)(el.props), out);
      }
      if (el.type === 'button' && el.props) {
        out.push({
          label: String(el.props['aria-label'] ?? ''),
          tip: String(el.props['data-tip'] ?? ''),
          text: extractText(el.props.children),
          onClick: el.props.onClick as () => void,
        });
      }
      if (el.props?.children) collectButtons(el.props.children, out);
      return out;
    };

    const sector: SectorMapping = {
      apexX: 320,
      apexY: 20,
      pxPerCm: 26,
      depthCm: 16,
      sectorRad: Math.PI / 2,
      invertLR: false,
      width: 640,
      height: 480,
    };
    const spectralZeroY = (scaleMps: number, baselineShiftMps: number, y = 360, height = 120): number => {
      const { vMin, vMax } = spectralRange({ ...spectralDefaultsFor('pw'), scaleMps, baselineShiftMps });
      const span = vMax - vMin;
      return y + Math.max(0, Math.min(1, vMax / span)) * height;
    };

    const staged = <T extends object>(store: { getInitialState: () => T }, patch: Partial<T>, run: () => void) => {
      const initial = store.getInitialState();
      const saved: Partial<T> = {};
      for (const k of Object.keys(patch) as (keyof T)[]) saved[k] = initial[k];
      Object.assign(initial, patch);
      try {
        run();
      } finally {
        Object.assign(initial, saved);
      }
    };

    const original = useSimStore.getState();
    try {
      // Color and CMM (normal and inverted): ↓ Bajar increases baselineShiftMps and moves color bar yZero downward; ↑ Subir moves it upward.
      for (const mod of ['color', 'cmm'] as const) {
        for (const invert of [false, true] as const) {
          const baseColor = { ...DEFAULT_COLOR, scaleMps: 0.6, baselineShiftMps: 0, invert };
          const patch = { modality: mod, frozen: false, color: baseColor };
          useSimStore.setState({ ...original, ...patch });
          if (!invert) {
            staged(useSimStore, patch, () => {
              const html = renderToStaticMarkup(createElement(ImageQuickBar));
              assert.match(html, /aria-label="Bajar línea base color[^"]*"[^>]*>.*↓/);
              assert.match(html, /aria-label="Subir línea base color[^"]*"[^>]*>.*↑/);
            });
          }

          const y0 = computeColorBarGeometry(mod, useSimStore.getState().color, sector, 640, 480, 620, false).yZero;
          const buttons = collectButtons(ImageQuickBarView({ s: useSimStore.getState() }));
          const downBtn = buttons.find((b) => b.label.startsWith('Bajar línea base color'))!;
          const upBtn = buttons.find((b) => b.label.startsWith('Subir línea base color'))!;
          assert.equal(downBtn.text, '↓');
          assert.equal(downBtn.tip, downBtn.label);
          assert.equal(upBtn.text, '↑');
          assert.equal(upBtn.tip, upBtn.label);

          downBtn.onClick();
          const afterDown = useSimStore.getState().color;
          assert.ok(afterDown.baselineShiftMps > 0, `${mod} (invert=${invert}): Bajar increments baselineShiftMps`);
          const yDown = computeColorBarGeometry(mod, afterDown, sector, 640, 480, 620, false).yZero;
          assert.ok(yDown > y0, `${mod} (invert=${invert}): Bajar increases yZero (${yDown} > ${y0})`);

          useSimStore.setState({ color: baseColor });
          collectButtons(ImageQuickBarView({ s: useSimStore.getState() }))
            .find((b) => b.label.startsWith('Subir línea base color'))!
            .onClick();
          const afterUp = useSimStore.getState().color;
          assert.ok(afterUp.baselineShiftMps < 0, `${mod} (invert=${invert}): Subir decrements baselineShiftMps`);
          const yUp = computeColorBarGeometry(mod, afterUp, sector, 640, 480, 620, false).yZero;
          assert.ok(yUp < y0, `${mod} (invert=${invert}): Subir decreases yZero (${yUp} < ${y0})`);
        }
      }

      // PW, CW and TDI (normal and inverted): ↓ Bajar increases baselineShiftMps and spectral zeroY; ↑ Subir decreases them.
      for (const mod of ['pw', 'cw', 'tdi'] as SpectralModality[]) {
        for (const invert of [false, true] as const) {
          const def = { ...spectralDefaultsFor(mod), baselineShiftMps: 0, invert };
          const patch = { modality: mod, frozen: false, spectral: def };
          useSimStore.setState({ ...original, ...patch });
          if (!invert) {
            staged(useSimStore, patch, () => {
              const html = renderToStaticMarkup(createElement(ImageQuickBar));
              assert.match(html, /aria-label="Bajar línea base espectral[^"]*"[^>]*>.*↓/);
              assert.match(html, /aria-label="Subir línea base espectral[^"]*"[^>]*>.*↑/);
            });
          }

          const z0 = spectralZeroY(def.scaleMps, 0);
          const buttons = collectButtons(ImageQuickBarView({ s: useSimStore.getState() }));
          const downBtn = buttons.find((b) => b.label.startsWith('Bajar línea base espectral'))!;
          const upBtn = buttons.find((b) => b.label.startsWith('Subir línea base espectral'))!;
          assert.equal(downBtn.text, '↓');
          assert.equal(downBtn.tip, downBtn.label);
          assert.equal(upBtn.text, '↑');
          assert.equal(upBtn.tip, upBtn.label);

          downBtn.onClick();
          const afterDown = useSimStore.getState().spectral;
          assert.ok(afterDown.baselineShiftMps > 0, `${mod} (invert=${invert}): Bajar increments spectral baselineShiftMps`);
          const zDown = spectralZeroY(afterDown.scaleMps, afterDown.baselineShiftMps);
          assert.ok(zDown > z0, `${mod} (invert=${invert}): Bajar increases spectral zeroY (${zDown} > ${z0})`);

          useSimStore.setState({ spectral: def });
          collectButtons(ImageQuickBarView({ s: useSimStore.getState() }))
            .find((b) => b.label.startsWith('Subir línea base espectral'))!
            .onClick();
          const afterUp = useSimStore.getState().spectral;
          assert.ok(afterUp.baselineShiftMps < 0, `${mod} (invert=${invert}): Subir decrements spectral baselineShiftMps`);
          const zUp = spectralZeroY(afterUp.scaleMps, afterUp.baselineShiftMps);
          assert.ok(zUp < z0, `${mod} (invert=${invert}): Subir decreases spectral zeroY (${zUp} < ${z0})`);
        }
      }
    } finally {
      useSimStore.setState(original);
    }
  });

  it('mirrors spectral baselineShiftMps when toggling Inv on ImageQuickBarView', () => {
    const collect = (
      node: unknown,
      out: Array<{ text: string; onClick: () => void }> = [],
    ) => {
      if (!node || typeof node !== 'object') return out;
      if (Array.isArray(node)) {
        for (const child of node) collect(child, out);
        return out;
      }
      const el = node as { type?: unknown; props?: Record<string, unknown> };
      if (typeof el.type === 'function') return collect((el.type as (p: unknown) => unknown)(el.props), out);
      if (el.type === 'button' && el.props) {
        out.push({
          text: typeof el.props.children === 'string' ? el.props.children : '',
          onClick: el.props.onClick as () => void,
        });
      }
      if (el.props?.children) collect(el.props.children, out);
      return out;
    };
    const original = useSimStore.getState();
    try {
      useSimStore.setState({
        ...original,
        modality: 'pw',
        frozen: false,
        spectral: { ...original.spectral, scaleMps: 1.0, baselineShiftMps: -0.35, invert: false },
      });
      const invBtn = collect(ImageQuickBarView({ s: useSimStore.getState() })).find(
        (b) => b.text === 'Inv',
      )!;
      invBtn.onClick();
      assert.equal(useSimStore.getState().spectral.invert, true);
      assert.equal(useSimStore.getState().spectral.baselineShiftMps, 0.35);

      collect(ImageQuickBarView({ s: useSimStore.getState() }))
        .find((b) => b.text === 'Inv')!
        .onClick();
      assert.equal(useSimStore.getState().spectral.invert, false);
      assert.equal(useSimStore.getState().spectral.baselineShiftMps, -0.35);

      // Zero stays +0 (never -0)
      useSimStore.setState({
        spectral: { ...useSimStore.getState().spectral, baselineShiftMps: 0, invert: false },
      });
      collect(ImageQuickBarView({ s: useSimStore.getState() }))
        .find((b) => b.text === 'Inv')!
        .onClick();
      assert.ok(Object.is(useSimStore.getState().spectral.baselineShiftMps, 0));
    } finally {
      useSimStore.setState(original);
    }
  });

  it('offers 1-click Sept/Lat mitral annular jump in A4C TDI (sandbox only, hidden in exam & non-A4C)', () => {
    const collect = (
      node: unknown,
      out: Array<{ text: string; pressed?: boolean; onClick: () => void }> = [],
    ) => {
      if (!node || typeof node !== 'object') return out;
      if (Array.isArray(node)) {
        for (const child of node) collect(child, out);
        return out;
      }
      const el = node as { type?: unknown; props?: Record<string, unknown> };
      if (typeof el.type === 'function') return collect((el.type as (p: unknown) => unknown)(el.props), out);
      if (el.type === 'button' && el.props) {
        out.push({
          text: typeof el.props.children === 'string' ? el.props.children : '',
          pressed: typeof el.props['aria-pressed'] === 'boolean' ? (el.props['aria-pressed'] as boolean) : undefined,
          onClick: el.props.onClick as () => void,
        });
      }
      if (el.props?.children) collect(el.props.children, out);
      return out;
    };
    const original = useSimStore.getState();
    try {
      useSimStore.setState({
        ...original,
        mode: 'sandbox',
        modality: 'tdi',
        targetViewId: 'a4c',
        presetAnim: null,
        frozen: false,
        settings: { ...original.settings, depthCm: 18, sectorDeg: 100 },
        cursorThetaRad: -0.22,
        gateDepthCm: 10.9,
        cursorByMode: {},
      });
      const btns = collect(ImageQuickBarView({ s: { ...useSimStore.getState(), activeViewId: 'a4c' } }));
      const sept = btns.find((b) => b.text === 'Sept');
      const lat = btns.find((b) => b.text === 'Lat');
      assert.ok(sept && lat, 'Sept and Lat buttons must render in A4C TDI');
      assert.equal(sept.pressed, true);
      assert.equal(lat.pressed, false);

      // Click Lat -> jumps cleanly to lateral mitral annulus and remembers in cursorByMode.tdi
      lat.onClick();
      assert.ok(useSimStore.getState().cursorThetaRad > 0.15, `expected lateral >0.15 rad, got ${useSimStore.getState().cursorThetaRad}`);
      assert.equal(useSimStore.getState().gateDepthCm, 10.6);
      assert.ok(useSimStore.getState().cursorByMode.tdi);

      // Click Sept -> jumps back to septal annulus
      sept.onClick();
      assert.ok(useSimStore.getState().cursorThetaRad < -0.15, `expected septal <-0.15 rad, got ${useSimStore.getState().cursorThetaRad}`);
      assert.equal(useSimStore.getState().gateDepthCm, 10.9);

      // Hidden in exam mode and on non-A4C views
      const examBtns = collect(
        ImageQuickBarView({ s: { ...useSimStore.getState(), mode: 'exam', activeViewId: 'a4c' } }),
      );
      assert.equal(examBtns.some((b) => b.text === 'Sept' || b.text === 'Lat'), false);
      const rvBtns = collect(
        ImageQuickBarView({ s: { ...useSimStore.getState(), activeViewId: 'rv-focused' } }),
      );
      assert.equal(rvBtns.some((b) => b.text === 'Sept' || b.text === 'Lat'), false);
    } finally {
      useSimStore.setState(original);
    }
  });

  it('offers 1-click VM/VT valve toggle in A4C CW (sandbox only, hidden in exam & non-A4C)', () => {
    const collect = (
      node: unknown,
      out: Array<{ text: string; pressed?: boolean; onClick: () => void }> = [],
    ) => {
      if (!node || typeof node !== 'object') return out;
      if (Array.isArray(node)) {
        for (const child of node) collect(child, out);
        return out;
      }
      const el = node as { type?: unknown; props?: Record<string, unknown> };
      if (typeof el.type === 'function') return collect((el.type as (p: unknown) => unknown)(el.props), out);
      if (el.type === 'button' && el.props) {
        out.push({
          text: typeof el.props.children === 'string' ? el.props.children : '',
          pressed: typeof el.props['aria-pressed'] === 'boolean' ? (el.props['aria-pressed'] as boolean) : undefined,
          onClick: el.props.onClick as () => void,
        });
      }
      if (el.props?.children) collect(el.props.children, out);
      return out;
    };
    const original = useSimStore.getState();
    try {
      useSimStore.setState({
        ...original,
        mode: 'sandbox',
        caseId: 'mitral-stenosis-severe',
        modality: 'cw',
        probe: { ...original.probe, grip: undefined },
        targetViewId: 'a4c',
        presetAnim: null,
        frozen: false,
        settings: { ...original.settings, depthCm: 18, sectorDeg: 100 },
        cursorThetaRad: 0.0,
        gateDepthCm: 9.8,
        cursorByMode: {},
      });
      const btns = collect(ImageQuickBarView({ s: { ...useSimStore.getState(), activeViewId: 'a4c' } }));
      const vm = btns.find((b) => b.text === 'VM');
      const vt = btns.find((b) => b.text === 'VT');
      assert.ok(vm && vt, 'VM and VT buttons must render in A4C CW');
      assert.equal(vm.pressed, true);
      assert.equal(vt.pressed, false);

      // Click VT -> jumps to tricuspid jet and stores in cursorByMode.cw
      vt.onClick();
      assert.ok(useSimStore.getState().cursorThetaRad < -0.35, `expected VT <-0.35 rad, got ${useSimStore.getState().cursorThetaRad}`);
      assert.equal(useSimStore.getState().gateDepthCm, 11.4);
      assert.ok(useSimStore.getState().cursorByMode.cw);

      // Click VM -> jumps back to mitral centerline
      vm.onClick();
      assert.ok(Math.abs(useSimStore.getState().cursorThetaRad) < 0.05);
      assert.equal(useSimStore.getState().gateDepthCm, 9.8);

      // Hidden in exam mode, non-A4C views, and non-CW modalities
      const examBtns = collect(
        ImageQuickBarView({ s: { ...useSimStore.getState(), mode: 'exam', activeViewId: 'a4c' } }),
      );
      assert.equal(examBtns.some((b) => b.text === 'VM' || b.text === 'VT'), false);
      const a5cBtns = collect(
        ImageQuickBarView({ s: { ...useSimStore.getState(), activeViewId: 'a5c' } }),
      );
      assert.equal(a5cBtns.some((b) => b.text === 'VM' || b.text === 'VT'), false);
    } finally {
      useSimStore.setState(original);
    }
  });
});
