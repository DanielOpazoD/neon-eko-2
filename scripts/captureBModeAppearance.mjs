// Run from the checkout to be measured. Its tsconfig also resolves the simulator's @ aliases.
import { writeFileSync } from 'node:fs';
import { join, resolve } from 'node:path';
import { pathToFileURL } from 'node:url';

const destination = process.argv[2];
if (!destination) throw Error('Pass the existing directory for the raw frame and maps');
const source = name => import(pathToFileURL(resolve('src', name)).href);
const { loadCaseById } = await source('cases/index.ts');
const { baseInput } = await source('simulator/core/baseInput.ts');
const { SimulatorCore } = await source('simulator/core/simulatorCore.ts');
const { pixelToPolar } = await source('simulator/renderer/scanConvert.ts');
const id = 'normal-excellent-window';
const model = loadCaseById(id);
if (model.id !== id) throw Error('Missing normal reference case');
const input = baseInput({
  quality: 'high', rendererBackend: 'procedural', anatomy: 'analytic', imageFormation: 'lattice',
  modality: '2d', display: { width: 480, height: 400 },
});
const core = new SimulatorCore(model, input);
try {
  const preset = core.request({ kind: 'canonicalControl', viewId: 'plax' });
  if (preset?.kind !== 'canonicalControl') throw Error('Missing PLAX preset');
  core.setInput({ ...input, probe: preset.control });
  const f = core.step(1 / 30);
  if (!f || f.rgba.byteLength !== f.width * f.height * 4) throw Error('Missing B-mode raster');
  const tissues = new Uint8Array(f.width * f.height);
  const structures = new Uint8Array(tissues.length);
  for (let y = 0; y < f.height; y++) {
    for (let x = 0; x < f.width; x++) {
      const polar = pixelToPolar(f.sector, x + 0.5, y + 0.5);
      if (Math.abs(polar.thetaRad) > f.polar.sectorRad / 2 || polar.rCm > f.polar.depthCm) continue;
      const hit = core.request({ kind: 'probePoint', ...polar });
      if (hit?.kind !== 'probePoint') throw Error('Missing anatomical sample');
      if (hit.point.inHeart) {
        const index = y * f.width + x;
        tissues[index] = hit.point.tissue;
        structures[index] = hit.point.structure;
      }
    }
  }
  writeFileSync(join(destination, 'frame.rgba'), Buffer.from(f.rgba));
  writeFileSync(join(destination, 'tissue.u8'), tissues);
  writeFileSync(join(destination, 'structure.u8'), structures);
  writeFileSync(join(destination, 'settings.json'), JSON.stringify({
    caseId: id, seed: model.seed, backend: f.stats.backend, anatomy: f.stats.anatomy,
    imageFormation: f.stats.imagen, quality: f.stats.tier, probe: preset.control, phase: f.phase,
    timeS: f.timeS, settings: input.settings, patient: input.patient, sectorMapping: f.sector,
    polar: f.polar, display: { width: f.width, height: f.height },
  }));
} finally {
  core.dispose();
}
