import assert from 'node:assert/strict';
import { mkdir } from 'node:fs/promises';
import { join } from 'node:path';

// Exercise only the starting preset, then use the same keyboard shortcuts as an operator.
// Read the worker's actual current view from the developer panel in the production build.
export async function checkProbeManeuversUi(page) {
  await page.getByRole('tab', { name: 'Vistas', exact: true }).click();
  const series = [
    { from: 'A4C', to: 'a5c', axis: 'tilt', delta: 9, key: 'Alt+ArrowUp', presses: 3 },
    { from: 'A4C', to: 'a2c', axis: 'rot', delta: -60, key: 'Shift+Q', presses: 4 },
    { from: 'PLAX', to: 'psax-pm', axis: 'rot', delta: 90, key: 'Shift+E', presses: 6 },
  ];
  async function frameAtView(view, after=0) {
    const snapshot = await page.waitForFunction(({ view, after }) => {
      const table = document.querySelector('.dev table');
      if (!table) return false;
      const data = Object.fromEntries([...table.rows].map(r => [...r.cells].map(c => c.textContent)));
      if (Number(data.frame) <= after || data.view?.split(' ')[0] !== view || data.present !== 'gpu') return false;
      const tokens = data.probe.split(' ');
      const probe = {};
      for (let i=0; i<tokens.length; i+=2) probe[tokens[i]] = Number(tokens[i+1]);
      return { frame:Number(data.frame), phase:Number(data.phase), view:data.view, probe,
        beamOrigin:data['beam origin'], beamForward:data['beam fwd'], backend:data.backend,
        presentation:data.present, planeError:data['plane err'] };
    }, { view, after }, { timeout: 10000, polling: 120 });
    return snapshot.jsonValue();
  }
  const report=[];
  for (const route of series) {
    await page.locator('.preset-grid.core').getByRole('button',{name:route.from,exact:true}).click();
    // The preset animation can last 3.5 s. Never interrupt it to manufacture an intermediate starting plane.
    await page.waitForTimeout(3600);
    const start = await frameAtView(route.from.toLowerCase());
    for (let i=0;i<route.presses;i++) await page.keyboard.press(route.key);
    const end = await frameAtView(route.to, start.frame+3);
    for (const key of Object.keys(start.probe)) {
      const change = end.probe[key]-start.probe[key];
      const increment = key === 'rot' ? ((change+540)%360)-180 : change;
      assert.equal(increment, key === route.axis ? route.delta : 0, route.to+' '+key);
    }
    assert.equal(start.beamOrigin, end.beamOrigin, 'The transducer moved during '+route.to);
    const entry = { ...route, start, end };
    if (route.to === 'a5c') {
      await page.locator('.preset-grid.core').getByRole('button', { name: 'A5C', exact: true }).click();
      await page.waitForTimeout(3600);
      const anatomicalPreset = await frameAtView(route.to, end.frame + 3);
      const tilt = anatomicalPreset.probe.tilt - start.probe.tilt;
      assert.ok(tilt === 4 || tilt === 5, 'The A5C view button must stop at the four-chamber plus LVOT section');
      assert.equal(anatomicalPreset.beamOrigin, start.beamOrigin);
      entry.anatomicalPreset = anatomicalPreset;
    }
    const screenshotDir = process.env.EKO_STEP3_SCREENSHOTS;
    if (screenshotDir) {
      await mkdir(screenshotDir, { recursive: true });
      await page.screenshot({ path: join(screenshotDir, route.to + '.png') });
    }
    report.push(entry);
  }
  return report;
}
