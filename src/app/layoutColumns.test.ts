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

  it('applies the laptop widths up to 1535 px, and the ≤1200 px widths over them', () => {
    const css = (file: string) => readFileSync(path.join(STYLES, file), 'utf8').replace(/\s+/g, ' ');
    assert.match(css('tokens-base.css'), /@media \(max-width: 1535px\) \{ \.app \{ --rail-w: 264px; --console-w: 288px; \} \}/);
    assert.match(css('navigator-panels.css'), /@media \(max-width: 1200px\) \{ \.app \{ --rail-w: 240px;/);
    // both are `.app` in a media rule: the stylesheet imported later wins, so the ≤1200 px one must come after
    const order = readFileSync(path.resolve(STYLES, '../styles.css'), 'utf8');
    assert.ok(order.indexOf('tokens-base.css') < order.indexOf('navigator-panels.css'), order);
  });

  it('stacks the image over the console only up to 1000 px, and keeps the frozen mode bar on one row above it', () => {
    const css = readFileSync(path.join(STYLES, 'rail-responsive-report.css'), 'utf8').replace(/\s+/g, ' ');
    assert.match(css, /@media \(max-width: 1000px\) \{ \.brand-sub,/);
    assert.doesNotMatch(css, /max-width: 1040px/);
    assert.match(css, /@media \(min-width: 1001px\) and \(max-width: 1535px\) \{ \.torso-tools/);
    // from 1001 to 1279 px the capture, captures and pointer buttons hide their words from view only (screen readers
    // still read them) and the cine slider narrows; the cine never wraps, so freezing keeps the image size
    const narrow = rules('rail-responsive-report.css');
    const label = narrow.find((r) => r.selector === '.modebar .btn-label');
    assert.ok(label && /clip-path: inset\(50%\)/.test(label.body) && !/display: none/.test(label.body), label?.body);
    assert.match(css, /@media \(max-width: 1279px\) \{ \.modebar \{ gap: 8px; padding: 0 10px; \} \.modebar \.btn-label \{[^}]*\} \.modebar \.cine input\[type='range'\] \{ min-width: 36px; \} \}/);
    const modeBar = readFileSync(path.resolve(STYLES, '../../ui/ModeBar.tsx'), 'utf8');
    assert.equal(modeBar.match(/className="btn-label"/g)?.length, 3);
  });
});
