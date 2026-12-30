import assert from 'node:assert/strict';
import { mkdirSync, mkdtempSync, readFileSync, readdirSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { dirname, join } from 'node:path';
import { it, type TestContext } from 'node:test';
import { runInNewContext } from 'node:vm';
import { createElement } from 'react';
import { renderToStaticMarkup } from 'react-dom/server';
import { TopBar, TopMenuContent } from '@/ui/TopBar';
import { createPwaStore, pwa } from './pwa';
import { buildSw, swBuildFlags } from '../../scripts/buildSw.mjs';

function output(t: TestContext) {
  const dir = mkdtempSync(join(tmpdir(), 'echotwin-sw-'));
  t.after(() => rmSync(dir, { recursive: true, force: true }));
  const refs = readdirSync('src/assets/images').filter(name => /^echo_ref_.*\.jpg$/.test(name));
  assert.equal(refs.length, 6);
  const urls = [
    '/index.html', '/manifest.webmanifest',
    '/icons/icon.svg', '/icons/icon-192.png', '/icons/icon-512.png', '/icons/icon-maskable-512.png',
    '/assets/index-1.js', '/assets/ui-2.js', '/assets/ai-3.js', '/assets/index-1.css', '/assets/mono-1.woff2',
    ...['sim', 'heartMesh', 'aiSeg', 'echoStrain'].map(name => '/assets/' + name + '.worker-1.js'),
    ...refs.map(name => '/src/assets/images/' + name),
  ];
  for (const file of [...urls, '/assets/aistudio/a.png', '/assets/aistudio/a.js', '/assets/app.js.map']) {
    mkdirSync(dirname(join(dir, file)), { recursive: true });
    writeFileSync(join(dir, file), file);
  }
  return { dir, urls: ['/', ...urls].sort() };
}

it('precaches the four workers, lazy chunks, fonts, icons and atlas with a stable content hash', t => {
  const { dir, urls } = output(t);
  const first = buildSw(dir);
  assert.deepEqual(first.urls, urls);
  assert.match(first.cacheName, /^echotwin-[a-f0-9]{8}$/);
  writeFileSync(join(dir, 'assets/aistudio/a.png'), 'ignored');
  assert.deepEqual(buildSw(dir), first);
  writeFileSync(join(dir, 'icons/icon.svg'), 'new content, same name');
  assert.notEqual(buildSw(dir).cacheName, first.cacheName);
});

it('shares one build and registration opt-out for pilots, test hooks and disabled builds', () => {
  assert.equal(swBuildFlags('production', {}).disableSw, false);
  assert.equal(swBuildFlags('pilot', {}).disableSw, true);
  for (const key of ['ECHOTWIN_PILOT', 'VITE_TEST_HOOKS', 'VITE_DISABLE_SW']) {
    assert.equal(swBuildFlags('production', { [key]: '1' }).disableSw, true);
  }
});

// Run the emitted script itself with isolated CacheStorage and a controllable network.
it('installs atomically, waits for consent, and keeps the active offline edition coherent', async t => {
  const { dir, urls } = output(t);
  const { cacheName } = buildSw(dir);
  const origin = 'https://local.test';
  const handlers = new Map<string, (event: unknown) => void>();
  const actions: string[] = [];
  const entries = new Map<string, string>();
  let installed: Request[] = [];
  let tabs = 2;
  const key = (req: string | Request) => typeof req === 'string' ? req : new URL(req.url).pathname;
  let online = false;
  let body = 'fresh';
  const cache = {
    async addAll(requests: Request[]) {
      assert.deepEqual(Array.from(requests, key), urls);
      if (!online) throw new Error('missing chunk');
      installed = requests;
      for (const url of urls) entries.set(url, 'initial');
    },
    async match(req: Request) {
      const saved = entries.get(key(req));
      return saved && new Response(saved);
    },
    async put(req: Request, response: Response) { entries.set(key(req), await response.text()); },
  };
  const previous = {
    async keys() {
      const headers = installed[0]!.headers;
      return [
        new Request(origin + '/assets/ui-0.js', { headers }),
        new Request(origin + '/assets/pilot-0.js'),
        new Request(origin + '/assets/ui-2.js', { headers }),
        new Request(origin + '/index.html', { headers }),
      ];
    },
    async match() { return new Response('previous'); },
  };
  runInNewContext(readFileSync(join(dir, 'sw.js'), 'utf8'), {
    URL, Response,
    Request: class extends Request {
      constructor(url: string, init: RequestInit) { super(origin + url, init); }
    },
    self: {
      location: { origin },
      addEventListener: handlers.set.bind(handlers),
      skipWaiting: async () => actions.push('skip'),
      clients: { claim: async () => actions.push('claim'), matchAll: async () => Array(tabs) },
    },
    caches: {
      open: async (name: string) => {
        if (name === 'echotwin-older') return previous;
        assert.equal(name, cacheName);
        return cache;
      },
      keys: async () => [cacheName, 'echotwin-older', 'other-app'],
      delete: async (name: string) => actions.push(name),
    },
    fetch: async () => {
      if (!online) throw new Error('offline');
      return new Response(body);
    },
  });
  async function dispatch(type: string, detail = {}) {
    const work: Promise<unknown>[] = [];
    let response: Promise<Response> | undefined;
    handlers.get(type)!({
      ...detail,
      waitUntil: (task: Promise<unknown>) => work.push(task),
      respondWith: (task: Promise<Response>) => { response = task; },
    });
    await Promise.all(work);
    return (await response)?.text();
  }
  const get = (path: string, mode = 'cors', method = 'GET') =>
    dispatch('fetch', { request: { url: new URL(path, origin).href, method, mode } });

  await assert.rejects(dispatch('install'), /missing chunk/);
  online = true;
  await dispatch('install');
  await dispatch('message', { data: { type: 'OTHER' } });
  assert.deepEqual(actions, []);
  await dispatch('message', { data: { type: 'SKIP_WAITING' } });
  await dispatch('activate');
  assert.deepEqual(actions, ['skip', 'echotwin-older', 'claim']);
  assert.equal(entries.get('/assets/ui-0.js'), 'previous');
  assert.equal(entries.get('/assets/ui-2.js'), 'initial');
  assert.equal(entries.get('/index.html'), 'initial');
  assert.equal(entries.has('/assets/pilot-0.js'), false);
  tabs = 1;
  entries.delete('/assets/ui-0.js');
  await dispatch('activate');
  assert.equal(entries.has('/assets/ui-0.js'), false);

  assert.equal(await get('https://other.test/icons/icon.svg'), undefined);
  assert.equal(await get('/icons/icon.svg', 'cors', 'POST'), undefined);
  assert.equal(await get('/sw.js'), undefined);
  assert.equal(await get('/assets/aistudio/a.js'), undefined);
  assert.equal(await get('/assets/aistudio/unused-abc.png'), undefined);
  assert.equal(await get('/assets/debug.js'), undefined);
  assert.equal(await get('/assets/ai-3.js'), 'initial');
  const extras = ['/assets/module-4.js', '/icons/alt.png', '/src/assets/images/extra.jpg'];
  for (const url of extras) assert.equal(await get(url), 'fresh');
  entries.delete('/assets/ai-3.js');
  assert.equal(await get('/assets/ai-3.js'), 'fresh');
  assert.equal(await get('/manifest.webmanifest'), 'initial');

  const current = '<script src="/assets/index-1.js"></script>';
  body = current;
  assert.equal(await get('/', 'navigate'), current);
  for (const page of ['pilot', '<link href="/assets/index-1.css">', '<script src="/assets/index-2.js"></script>']) {
    body = page;
    assert.equal(await get('/', 'navigate'), body);
  }
  online = false;
  assert.equal(await get('/', 'navigate'), current);
  assert.equal(await get('/manifest.webmanifest'), 'fresh');
  assert.equal(await get('/assets/ai-3.js'), 'fresh');
  for (const url of extras) assert.equal(await get(url), 'fresh');
});

class WorkerStub extends EventTarget {
  state = 'installed';
  messages: unknown[] = [];
  postMessage(data: unknown) {
    this.messages.push(data);
  }
}

function pwaBrowser() {
  const registrations: string[] = [];
  const registration = Object.assign(new EventTarget(), {
    installing: null as WorkerStub | null,
    waiting: null as WorkerStub | null,
  });
  const workers = Object.assign(new EventTarget(), {
    controller: null as WorkerStub | null,
    async register(script: string) {
      registrations.push(script);
      return registration;
    },
  });
  const browser = Object.assign(new EventTarget(), {
    isSecureContext: true,
    navigator: { onLine: true, standalone: false, serviceWorker: workers },
    matchMedia: () => ({ matches: false }),
    location: { reloads: 0, reload() { this.reloads++; } },
  });
  const win = browser as unknown as Window;
  return { browser, win, workers, registration, registrations };
}

it('only an enabled production script in a secure, supported browser registers', async () => {
  for (const scenario of ['disabled', 'insecure', 'unsupported', 'enabled']) {
    const { browser, win, registrations } = pwaBrowser();
    if (scenario === 'insecure') browser.isSecureContext = false;
    if (scenario === 'unsupported') Reflect.deleteProperty(browser.navigator, 'serviceWorker');
    const store = createPwaStore();
    await store.start(win, scenario === 'disabled' ? null : '/sw.js');
    assert.deepEqual(registrations, scenario === 'enabled' ? ['/sw.js'] : []);
    browser.dispatchEvent(new Event('offline'));
    assert.equal(store.getSnapshot().online, false);
  }
});

it('blocked registration is silent and leaves connectivity feedback operational', async () => {
  const { browser, win, workers } = pwaBrowser();
  workers.register = async () => { throw new Error('blocked'); };
  browser.navigator.onLine = false;
  const store = createPwaStore();
  await store.start(win, '/sw.js').catch(() => {});
  assert.equal(store.getSnapshot().updateReady, false);
  assert.equal(store.getSnapshot().online, false);
  let updates = 0;
  const stop = store.subscribe(() => updates++);
  browser.dispatchEvent(new Event('online'));
  assert.equal(store.getSnapshot().online, true);
  stop();
  browser.dispatchEvent(new Event('offline'));
  assert.equal(updates, 1);
});

it('install prompt is deferred, single-use and forgotten after appinstalled', async () => {
  const { browser, win, workers } = pwaBrowser();
  const store = createPwaStore();
  await store.start(win, '/sw.js');
  let prompts = 0;
  const event = Object.assign(new Event('beforeinstallprompt', { cancelable: true }), {
    async prompt() { prompts++; },
  });
  browser.dispatchEvent(event);
  assert.ok(event.defaultPrevented);
  assert.equal(store.getSnapshot().canInstall, false);
  workers.controller = new WorkerStub();
  workers.dispatchEvent(new Event('controllerchange'));
  assert.equal(store.getSnapshot().canInstall, true);
  await store.getSnapshot().promptInstall();
  await store.getSnapshot().promptInstall();
  assert.equal(prompts, 1);
  assert.equal(store.getSnapshot().canInstall, false);
  assert.equal(store.getSnapshot().installed, false);
  browser.dispatchEvent(event);
  browser.dispatchEvent(new Event('appinstalled'));
  assert.equal(store.getSnapshot().installed, true);
  assert.equal(store.getSnapshot().canInstall, false);
  await store.getSnapshot().promptInstall();
  assert.equal(prompts, 1);
});

it('standalone launches on iOS and desktop never offer installation', async () => {
  for (const ios of [true, false]) {
    const { browser, win } = pwaBrowser();
    browser.navigator.standalone = ios;
    browser.matchMedia = () => ({ matches: !ios });
    const store = createPwaStore();
    await store.start(win, '/sw.js');
    browser.dispatchEvent(new Event('beforeinstallprompt'));
    assert.equal(store.getSnapshot().installed, true);
    assert.equal(store.getSnapshot().canInstall, false);
  }
});

it('first control and updates accepted by another tab never reload a running study', async () => {
  const { browser, win, workers, registration } = pwaBrowser();
  const store = createPwaStore();
  registration.waiting = new WorkerStub();
  await store.start(win, '/sw.js');
  assert.equal(store.getSnapshot().updateReady, false);
  workers.controller = registration.waiting;
  registration.waiting = null;
  workers.dispatchEvent(new Event('controllerchange'));
  const update = new WorkerStub();
  registration.installing = update;
  registration.dispatchEvent(new Event('updatefound'));
  assert.equal(store.getSnapshot().updateReady, false);
  registration.installing = null;
  registration.waiting = update;
  update.dispatchEvent(new Event('statechange'));
  assert.equal(store.getSnapshot().updateReady, true);
  assert.deepEqual(update.messages, []);
  registration.waiting = null;
  workers.controller = update;
  workers.dispatchEvent(new Event('controllerchange'));
  assert.equal(store.getSnapshot().updateReady, false);
  assert.equal(browser.location.reloads, 0);
});

it('a waiting update activates once on explicit request and reloads only upon control', async () => {
  const { browser, win, workers, registration } = pwaBrowser();
  let approved = false;
  const store = createPwaStore(() => approved);
  workers.controller = new WorkerStub();
  const update = registration.waiting = new WorkerStub();
  await store.start(win, '/sw.js');
  assert.equal(store.getSnapshot().updateReady, true);
  assert.equal(store.getSnapshot().applyUpdate(true), false);
  assert.equal(store.getSnapshot().updateReady, true);
  assert.deepEqual(update.messages, []);
  approved = true;
  assert.equal(store.getSnapshot().applyUpdate(true), true);
  assert.equal(store.getSnapshot().applyUpdate(true), false);
  assert.deepEqual(update.messages, [{ type: 'SKIP_WAITING' }]);
  assert.equal(browser.location.reloads, 0);
  assert.equal(store.takeReloadConfirmation(), false);
  registration.waiting = null;
  workers.controller = update;
  workers.dispatchEvent(new Event('controllerchange'));
  workers.dispatchEvent(new Event('controllerchange'));
  assert.equal(browser.location.reloads, 1);
  assert.equal(store.takeReloadConfirmation(), true);
  assert.equal(store.takeReloadConfirmation(), false);
});

it('TopBar and menu expose offline, install and update controls only when relevant', async () => {
  const { browser, win, workers, registration } = pwaBrowser();
  const bar = () => renderToStaticMarkup(createElement(TopBar));
  const menu = () => renderToStaticMarkup(createElement(TopMenuContent, {
    close() {}, recording: false, setRecording() {},
  }));
  assert.doesNotMatch(bar(), /Sin conexión/);
  assert.doesNotMatch(menu(), /Instalar aplicación|Actualizar aplicación/);
  workers.controller = new WorkerStub();
  registration.waiting = new WorkerStub();
  await pwa.start(win, '/sw.js');
  browser.dispatchEvent(new Event('offline'));
  browser.dispatchEvent(new Event('beforeinstallprompt'));
  assert.match(bar(), /Sin conexión/);
  assert.match(menu(), /Instalar aplicación \(offline\)/);
  assert.match(menu(), /Actualizar aplicación/);
  browser.dispatchEvent(new Event('online'));
  browser.dispatchEvent(new Event('appinstalled'));
  assert.doesNotMatch(bar(), /Sin conexión/);
  assert.doesNotMatch(menu(), /Instalar aplicación/);
});
