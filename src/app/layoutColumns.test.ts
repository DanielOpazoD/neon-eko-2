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
    const blocks = mediaBlocks('rail-responsive-report.css');
    const maxWidth = (q: string) => Number(/max-width: (\d+)px/.exec(q)?.[1] ?? NaN);
    const stacked = blocks.find((b) => b.rules.some((r) => r.selector === '.mobile-panels'));
    assert.ok(stacked, 'the stacked block');
    assert.equal(maxWidth(stacked.query), 1000);
    assert.ok(blocks.every((b) => !/1040px/.test(b.query)), 'no rule left at the old 1040 px breakpoint');
    // the frozen bar's words are hidden from view only (screen readers keep them), only frozen, up to just under 1280 px
    const narrow = blocks.find((b) => b.rules.some((r) => r.selector === '.modebar.frozen .btn-label'));
    assert.ok(narrow && maxWidth(narrow.query) >= 1100 && maxWidth(narrow.query) < 1280, narrow?.query);
    const hidden = narrow.rules.find((r) => r.selector === '.modebar.frozen .btn-label')!.body;
    assert.match(hidden, /clip-path: inset\(50%\)/);
    assert.doesNotMatch(hidden, /display: none/);
    assert.ok(!narrow.rules.some((r) => r.selector === '.modebar .btn-label'), 'the live bar keeps its words');
    // a save's result stays visible while the words are hidden
    assert.ok(narrow.rules.some((r) => r.selector === '.modebar.frozen .store-btn[data-flash] .btn-label'));
    // the cine never wraps onto a second row in the side-by-side layout, so freezing keeps the image size
    assert.ok(!narrow.rules.some((r) => /\.cine$/.test(r.selector) && /flex: 1 0 100%/.test(r.body)));
    const modeBar = readFileSync(path.resolve(STYLES, '../../ui/ModeBar.tsx'), 'utf8');
    assert.equal(modeBar.match(/className="btn-label"/g)?.length, 2);
    assert.match(modeBar, /aria-live="polite"/);
  });

  it('keeps viewport bottom overlays (.quick-bar, .chamber-phase-bar, .frozen-measure, .color-box-notice) clear of .hud-br and each other', () => {
    for (const sel of ['.quick-bar', '.chamber-phase-bar', '.frozen-measure']) {
      const decl = body('interactions-v2.css', sel);
      assert.match(decl, /bottom: 44px;/, `${sel} sits above the ECG strip`);
      assert.match(decl, /max-width: calc\(100% - var\(--hud-br-w, 170px\) - 28px\);/, `${sel} leaves room for .hud-br`);
    }
    const notice = body('console-display.css', '.color-box-notice');
    assert.match(notice, /bottom: 84px;/, '.color-box-notice sits above .quick-bar / .frozen-measure');
    assert.match(notice, /max-width: calc\(100% - var\(--hud-br-w, 170px\) - 28px\);/, '.color-box-notice leaves room for .hud-br');
  });
});

/** The `@media` blocks of a stylesheet, comments removed: the query and the rules inside it. */
function mediaBlocks(file: string): { query: string; rules: { selector: string; body: string }[] }[] {
  const css = readFileSync(path.join(STYLES, file), 'utf8').replace(/\/\*[\s\S]*?\*\//g, '');
  const out: { query: string; rules: { selector: string; body: string }[] }[] = [];
  for (const m of css.matchAll(/@media ([^{]+)\{/g)) {
    let depth = 1;
    let i = m.index! + m[0].length;
    const from = i;
    for (; i < css.length && depth > 0; i++) depth += css[i] === '{' ? 1 : css[i] === '}' ? -1 : 0;
    const inner = css.slice(from, i - 1);
    out.push({
      query: m[1]!.trim(),
      rules: [...inner.matchAll(/([^{}]+)\{([^{}]*)\}/g)].map((r) => ({
        selector: r[1]!.trim(),
        body: r[2]!.replace(/\s+/g, ' ').trim(),
      })),
    });
  }
  return out;
}
