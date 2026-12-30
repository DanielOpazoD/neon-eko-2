const HASHED_ASSET = /^\/assets\/[\w.-]+-[\w-]+\.\w+$/;
const PRECACHE_HEADER = 'X-EchoTwin-Precache';
const ENTRY = PRECACHE.find(path => /^\/assets\/index-[\w-]+\.js$/.test(path));

self.addEventListener('install', event => {
  // addAll commits as a single batch. An incomplete edition never replaces the active one.
  const requests = PRECACHE.map(url => new Request(url, {
    cache: 'reload', headers: { [PRECACHE_HEADER]: '1' },
  }));
  event.waitUntil(caches.open(CACHE_NAME).then(cache => cache.addAll(requests)));
});

self.addEventListener('message', event => {
  if (event.data?.type === 'SKIP_WAITING') event.waitUntil(self.skipWaiting());
});

// Another tab can still need its old imports. Keep only immutable precached assets,
// never a previous document or a runtime miss from another edition.
async function keepImports(old, current) {
  for (const request of await old.keys()) {
    const path = new URL(request.url).pathname;
    if (!request.headers.has(PRECACHE_HEADER) || !HASHED_ASSET.test(path) || PRECACHE.includes(path)) continue;
    const chunk = await old.match(request);
    if (chunk) await current.put(request, chunk);
  }
}

async function activate() {
  const stale = (await caches.keys()).filter(key => key.startsWith('echotwin-') && key !== CACHE_NAME);
  const windows = await self.clients.matchAll({ type: 'window', includeUncontrolled: true });
  for (const key of stale) {
    if (windows.length > 1) await keepImports(await caches.open(key), await caches.open(CACHE_NAME));
    await caches.delete(key);
  }
  await self.clients.claim();
}

self.addEventListener('activate', event => event.waitUntil(activate()));

async function refresh(cache, request) {
  const response = await fetch(request);
  if (response.ok) await cache.put(request, response.clone()).catch(() => {});
  return response;
}

async function navigate(cache, request, path) {
  const response = await fetch(request).catch(() => null);
  if (!response?.ok) return (await cache.match('/index.html')) || response || Response.error();
  // Serve fresh documents, but never overwrite the offline shell with another build
  // (or the blind pilot served on the same loopback port).
  if (path === '/' || path === '/index.html') {
    const assets = (await response.clone().text()).match(/\/assets\/[\w.-]+\.(?:js|css)/g);
    if (assets?.includes(ENTRY) && assets.every(asset => PRECACHE.includes(asset))) {
      await cache.put('/index.html', response.clone()).catch(() => {});
    }
  }
  return response;
}

self.addEventListener('fetch', event => {
  const { request } = event;
  if (request.method !== 'GET') return;
  const { origin, pathname } = new URL(request.url);
  if (origin !== self.location.origin || pathname === '/sw.js' || pathname.startsWith('/assets/aistudio/')) return;

  if (request.mode === 'navigate') {
    event.respondWith(caches.open(CACHE_NAME).then(cache => navigate(cache, request, pathname)));
  } else if (pathname === '/manifest.webmanifest') {
    const cache = caches.open(CACHE_NAME);
    const fresh = cache.then(c => refresh(c, request));
    event.waitUntil(fresh.catch(() => {}));
    event.respondWith(cache.then(async c => (await c.match(request)) || fresh));
  } else if (HASHED_ASSET.test(pathname) || pathname.startsWith('/icons/') ||
    pathname.startsWith('/src/assets/images/') || (pathname.startsWith('/assets/') && PRECACHE.includes(pathname))) {
    event.respondWith(caches.open(CACHE_NAME).then(async cache =>
      (await cache.match(request)) || refresh(cache, request)));
  }
});
