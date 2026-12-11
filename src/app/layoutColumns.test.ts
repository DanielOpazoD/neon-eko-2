import { describe, it } from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import path from 'node:path';

const STYLES = path.resolve(import.meta.dirname, 'styles');

/** The innermost rules of a stylesheet (a rule inside `@media` too), comments removed: selector → declarations. */
function rules(file: string): { selector: string; body: string }[] {
  const css = readFileSync(path.join(STYLES, file), 'utf8').replace(/\/\*[\s\S]*?\*\//g, '');
  return [...css.matchAll(/([^{}]+)\{([^{}]*)\}/g)].map((m) => ({
    selector: m[1]!.trim(),
    body: m[2]!.replace(/\s+/g, ' ').trim(),
  }));
}

function body(file: string, selector: string, index = 0): string {
  const found = rules(file).filter((r) => r.selector === selector);
  assert.ok(found[index], `${file}: ${selector} #${index}`);
  return found[index]!.body;
}

describe('app columns', () => {
  it('builds the grid from two variables, so a width rule never resets the other column', () => {
    assert.match(body('tokens-base.css', '.app'), /grid-template-columns: var\(--rail-w\) 1fr var\(--console-w\);/);
    assert.match(body('tokens-base.css', '.app'), /--rail-w: 312px; --console-w: 316px;/);
    // collapsing or hiding the rail sets the rail alone: at ≤1200 px the console stayed 316 px wide
    assert.equal(body('tokens-base.css', '.app.rail-mini'), '--rail-w: 56px;');
    assert.equal(body('tokens-base.css', '.app.no-torso'), '--rail-w: 0px;');
  });

  it('narrows the side columns on laptops and below 1200 px, through the variables only', () => {
    const laptop = rules('tokens-base.css').filter((r) => r.selector === '.app').map((r) => r.body);
    assert.ok(laptop.includes('--rail-w: 264px; --console-w: 288px;'), laptop.join(' | '));
    const small = rules('navigator-panels.css').filter((r) => r.selector === '.app').map((r) => r.body);
    assert.deepEqual(small, ['--rail-w: 240px; --console-w: 252px;']);
  });
});
