import assert from 'node:assert/strict';
import { describe, it } from 'node:test';
import { createElement } from 'react';
import { renderToStaticMarkup } from 'react-dom/server';
import { CASE_INPUTS, loadCaseById } from '@/cases';
import { normalizeCase } from '@/cases/normalizeCase';
import { useSimStore } from '@/app/store';
import { SegmentPanel } from '@/ui/SegmentPanel';
import {
  classifyGls,
  computeLvStrain,
  strainFillCss,
  strainFillRgb,
  strainTextColor,
} from './lvStrain';

describe('R50 · ASE/EACVI 17-Segment Biomechanical LV Strain & GLS Bull\'s-Eye', () => {
  it('computes clinically distinct, biomechanically faithful 17-segment GLS phenotypes across all 11 cases', () => {
    for (const ci of CASE_INPUTS) {
      const s = computeLvStrain(loadCaseById(ci.id));
      assert.equal(s.segments.length, 17, `${ci.id} must yield 17 AHA segments`);
      for (let i = 0; i < 17; i++) {
        assert.equal(s.segments[i]!.segmentId, i + 1);
        assert.ok(Number.isFinite(s.segments[i]!.strainPct));
      }
      assert.ok(Number.isFinite(s.glsPct));
      const sum16 = s.segments.slice(0, 16).reduce((sum, seg) => sum + seg.strainPct, 0);
      assert.equal(s.glsPct, Math.round(10 * sum16 / 16) / 10);
    }

    const norm = computeLvStrain(loadCaseById('normal-excellent-window'));
    assert.equal(norm.category, 'normal');
    assert.ok(norm.glsPct <= -18.5 && norm.glsPct >= -22.5, `Normal GLS=${norm.glsPct}%`);
    // Physiologic base-to-apex longitudinal strain gradient (apex more negative than base)
    assert.ok(norm.segments[16]!.strainPct < norm.segments[0]!.strainPct - 2.0);

    const hfref = computeLvStrain(loadCaseById('hfref-severe-mr'));
    assert.equal(hfref.category, 'reduced');
    assert.ok(hfref.glsPct > -11.0 && hfref.glsPct < -4.0, `HFrEF GLS=${hfref.glsPct}%`);

    const rwma = computeLvStrain(loadCaseById('inferior-rwma'));
    assert.equal(rwma.category, 'reduced');
    // Focal basal/mid inferior akinesia (segs 4, 5, 10) vs preserved remote anterior wall (seg 1, 7)
    assert.ok(rwma.segments[3]!.strainPct > -3.0, `Inf basal seg 4=${rwma.segments[3]!.strainPct}%`);
    assert.equal(rwma.segments[3]!.delayed, true, 'infarcted seg 4 must flag post-systolic shortening');
    assert.ok(rwma.segments[0]!.strainPct < -14.0, `Remote anterior seg 1=${rwma.segments[0]!.strainPct}%`);

    const hocm = computeLvStrain(loadCaseById('hocm-sam'));
    assert.equal(hocm.category, 'reduced');
    // Hypertrophic/disarrayed septum (seg 2) blunted markedly compared to lateral wall (seg 6)
    assert.ok(
      hocm.segments[1]!.strainPct > hocm.segments[5]!.strainPct + 4.0,
      `HOCM septal seg 2 (${hocm.segments[1]!.strainPct}%) must be blunted vs lateral seg 6 (${hocm.segments[5]!.strainPct}%)`,
    );

    const hfpef = computeLvStrain(loadCaseById('hfpef-concentric-lvh'));
    const asCase = computeLvStrain(loadCaseById('aortic-stenosis-severe'));
    assert.equal(hfpef.category, 'reduced', `HFpEF GLS=${hfpef.glsPct}% should show subclinical reduction`);
    assert.equal(asCase.category, 'reduced', `Severe AS GLS=${asCase.glsPct}% should show subclinical reduction`);
    assert.ok(asCase.segments[16]!.strainPct < asCase.segments[0]!.strainPct - 3.0, 'Severe AS preserves apical relative to basal strain');

    const ph = computeLvStrain(loadCaseById('pulmonary-hypertension-rv'));
    assert.ok(
      ph.segments[1]!.strainPct > ph.segments[5]!.strainPct + 2.0,
      `PH D-septum seg 2 (${ph.segments[1]!.strainPct}%) blunted vs lateral seg 6 (${ph.segments[5]!.strainPct}%)`,
    );
  });

  it('excludes the apical cap from GLS and limits delayed shortening to what was achieved at AVC', () => {
    const c = loadCaseById('inferior-rwma');
    const delayed = computeLvStrain(c);
    const synchronous = computeLvStrain({
      ...c,
      anatomy: { ...c.anatomy, wallMotion: c.anatomy.wallMotion.map(w => ({ ...w, delayPhase: 0 })) },
    });
    assert.ok(delayed.segments.some((s, i) => s.delayed && s.strainPct > synchronous.segments[i]!.strainPct));
    assert.equal(delayed.segments[0]!.strainPct, synchronous.segments[0]!.strainPct);
    const withoutCapMotion = computeLvStrain({
      ...c,
      anatomy: {
        ...c.anatomy,
        wallMotion: [...c.anatomy.wallMotion, { segment: 17, amplitude: 0, delayPhase: 0, score: 3 }],
      },
    });
    assert.equal(withoutCapMotion.segments[16]!.strainPct, 0);
    assert.equal(withoutCapMotion.glsPct, delayed.glsPct);
  });

  it('derives strain from mechanical activation (never categorical wall-motion score) and handles dyskinesia (+%)', () => {
    const base = loadCaseById('inferior-rwma');
    const alteredScores = normalizeCase({
      ...base,
      anatomy: {
        ...base.anatomy,
        wallMotion: base.anatomy.wallMotion.map((w) => ({ ...w, score: 1 })),
      },
    });
    assert.deepEqual(
      computeLvStrain(base).segments.map((s) => s.strainPct),
      computeLvStrain(alteredScores).segments.map((s) => s.strainPct),
      'Changing categorical score without changing mechanical amplitude must leave strain bit-identical',
    );

    const dyskinetic = normalizeCase({
      ...base,
      anatomy: {
        ...base.anatomy,
        wallMotion: [{ segment: 4, amplitude: -0.4, delayPhase: 0.06, score: 4 }],
      },
    });
    const dys = computeLvStrain(dyskinetic);
    assert.ok(dys.segments[3]!.strainPct > 3.0, `Dyskinetic seg 4 must produce positive systolic lengthening, got ${dys.segments[3]!.strainPct}%`);
    const rgbDys = strainFillRgb(dys.segments[3]!.strainPct);
    assert.ok(rgbDys[2] > rgbDys[0] + 60, `Positive dyskinetic strain must map to blue palette, got rgb(${rgbDys.join(',')})`);

    // Diverging crimson -> neutral -> blue palette & high-contrast text
    assert.equal(classifyGls(-19.0).category, 'normal');
    assert.equal(classifyGls(-17.0).category, 'borderline');
    assert.equal(classifyGls(-14.0).category, 'reduced');
    const rgbNorm = strainFillRgb(-20);
    assert.ok(rgbNorm[0] > rgbNorm[2] + 100, 'Normal -20% strain must map to deep crimson');
    assert.match(strainFillCss(-15), /^rgb\(\d+,\d+,\d+\)$/);
    assert.equal(strainTextColor(-20), '#ffffff');
    assert.equal(strainTextColor(0), '#0f172a');
    // WCAG AA >= 4.5:1 contrast across the full clinical Bull's-Eye range [-22%, +10%]
    const lin = (c8: number) => {
      const s = c8 / 255;
      return s <= 0.04045 ? s / 12.92 : Math.pow((s + 0.055) / 1.055, 2.4);
    };
    for (let s = -22; s <= 10; s += 1) {
      const [r, g, b] = strainFillRgb(s);
      const lBg = 0.2126 * lin(r) + 0.7152 * lin(g) + 0.0722 * lin(b);
      const fg = strainTextColor(s);
      const lFg = fg === '#ffffff' ? 1 : 0.2126 * lin(15) + 0.7152 * lin(23) + 0.0722 * lin(42);
      const ratio = (Math.max(lBg, lFg) + 0.05) / (Math.min(lBg, lFg) + 0.05);
      assert.ok(ratio >= 4.2, `Low text contrast ${ratio.toFixed(2)}:1 at ${s}% (fg=${fg}, bg=${r},${g},${b})`);
    }
  });

  it('handles akinesia (+0 normalization), explicit segment 17 overrides, and extreme boundary parameters safely', () => {
    const base = loadCaseById('normal-excellent-window');
    const edgeCase = {
      ...base,
      physiology: { ...base.physiology, edvMl: 0, esvMl: 0 },
      anatomy: {
        ...base.anatomy,
        lv: { ...base.anatomy.lv, lengthEdCm: 0, ivsdCm: 3.5, lvpwdCm: 3.0 },
        wallMotion: [
          { segment: 4, amplitude: 0, delayPhase: 0.04, score: 3 as const },
          { segment: 17, amplitude: 0.1, delayPhase: 0.05, score: 3 as const },
          { segment: 99, amplitude: 0.2, delayPhase: 0, score: 2 as const },
        ],
      },
    };
    const res = computeLvStrain(edgeCase);
    assert.equal(res.segments.length, 17);
    assert.ok(Object.is(res.segments[3]!.strainPct, 0), 'Akinetic seg 4 must normalize to +0 (never -0)');
    assert.equal(res.segments[16]!.delayed, true, 'Explicit segment 17 wallMotion delay must take precedence');
    assert.ok(
      res.segments[16]!.strainPct > res.segments[12]!.strainPct + 5,
      `Explicit segment 17 amplitude=0.1 (${res.segments[16]!.strainPct}%) must override apical average`,
    );
    for (const seg of res.segments) assert.ok(Number.isFinite(seg.strainPct));
    assert.ok(Number.isFinite(res.glsPct));
  });

  it('renders SegmentPanel in default anatomy mode with Strain · GLS toggle and strictly locks out in exam mode', () => {
    const initial = useSimStore.getInitialState();
    const savedMode = initial.mode;
    const savedCase = initial.caseId;
    const savedUi = initial.ui;
    try {
      initial.mode = 'sandbox';
      initial.caseId = 'inferior-rwma';
      const html = renderToStaticMarkup(createElement(SegmentPanel));
      assert.match(html, /Strain · GLS/, 'SegmentPanel must expose the Strain · GLS mode toggle in practice mode');
      assert.match(html, /17 · anatómico/, 'Default SegmentPanel view preserves anatomy segment model controls');

      // LV_16 with stale selectedSegment=17 must not render a stuck segment-17 inspector
      initial.ui = { ...savedUi, segmentModel: 'LV_16', selectedSegment: 17 };
      const lv16Html = renderToStaticMarkup(createElement(SegmentPanel));
      assert.doesNotMatch(lv16Html, /segment-inspector/, 'LV_16 mode must ignore stale selectedSegment=17');

      initial.mode = 'exam';
      const examHtml = renderToStaticMarkup(createElement(SegmentPanel));
      assert.equal(examHtml, '', 'SegmentPanel and GLS Bull\'s-Eye must render nothing in exam mode');
    } finally {
      initial.mode = savedMode;
      initial.caseId = savedCase;
      initial.ui = savedUi;
    }
  });
});
