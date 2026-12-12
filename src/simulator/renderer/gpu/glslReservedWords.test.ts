import assert from 'node:assert/strict';
import { describe, it } from 'node:test';
import * as common from './glslCommon';
import * as doppler from './glslDoppler';
import * as generated from './glslGenerated';
import * as heart from './glslHeart';
import * as chambers from './glslHeartChambers';
import * as heartConstants from './glslHeartConstants';
import * as valves from './glslHeartValves';
import * as image from './glslImage';
import * as passes from './glslPasses';
import * as scatterers from './glslScatterers';
import * as strip from './glslStrip';
import * as thorax from './glslThorax';
import * as volumeHeart from './glslVolumeHeart';

/**
 * Words GLSL ES 3.00 keeps as keywords or reserves (spec §3.8). The JavaScript mirrors of the shaders (shaderMirrors)
 * accept any of them as a name, and the simulated GL of the parity tests compiles nothing: a local `float flat` in the
 * SRI pass compiled nowhere in WebGL2 ("'flat' : syntax error"), and every machine lost the GPU pipeline.
 */
const RESERVED = new Set([
  'attribute', 'varying', 'coherent', 'volatile', 'restrict', 'readonly', 'writeonly', 'resource', 'atomic_uint',
  'noperspective', 'patch', 'sample', 'subroutine', 'common', 'partition', 'active', 'asm', 'class', 'union', 'enum',
  'typedef', 'template', 'this', 'goto', 'inline', 'noinline', 'public', 'static', 'extern', 'external', 'interface',
  'long', 'short', 'double', 'half', 'fixed', 'unsigned', 'superp', 'input', 'output', 'filter', 'sizeof', 'cast',
  'namespace', 'using', 'flat', 'smooth', 'centroid', 'layout', 'uniform', 'precision', 'invariant', 'discard',
  'struct', 'switch', 'default', 'case', 'in', 'out', 'inout', 'lowp', 'mediump', 'highp',
]);

const TYPE = String.raw`(?:float|int|uint|bool|[iub]?vec[234]|mat[234](?:x[234])?)`;
const DECLARATION = new RegExp(String.raw`\b${TYPE}\s+([A-Za-z_]\w*)`, 'g');

function shaderSources(): [string, string][] {
  const modules = { common, doppler, generated, heart, chambers, heartConstants, valves, image, passes, scatterers, strip,
    thorax, volumeHeart };
  const out: [string, string][] = [];
  for (const [mod, exports] of Object.entries(modules)) {
    for (const [name, value] of Object.entries(exports)) {
      if (typeof value === 'string' && /\b(?:float|vec[234])\b/.test(value)) out.push([`${mod}.${name}`, value]);
    }
  }
  return out;
}

describe('GLSL sources', () => {
  it('name no variable, parameter or function with a GLSL ES 3.00 reserved word', () => {
    const sources = shaderSources();
    assert.ok(sources.some(([name]) => name === 'image.GLSL_CONSOLE_FRAG'), 'the console pass is scanned');
    const bad: string[] = [];
    for (const [name, src] of sources) {
      for (const m of src.matchAll(DECLARATION)) if (RESERVED.has(m[1]!)) bad.push(`${name}: ${m[0]}`);
    }
    assert.deepEqual(bad, []);
  });
});
