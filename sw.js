const CACHE_NAME = "anongpt-v50";
const SHELL_ASSETS = [
  "./",
  "./index.html",
  "./styles.css",
  "./assets/logo.svg",
  "./assets/onionize.png",
  "./assets/konata-thinking.gif",
  "./assets/tor-connection.gif",
  "./vendor/archweb.css",
  "./vendor/archlinux_common_style/generic.css",
  "./vendor/archlinux_common_style/navbar.css",
  "./vendor/bridges/tor-browser-builtin.json",
  "./app.js",
  "./manifest.webmanifest",
  "./policy/routing-policy.json",
  "./src/pii.js",
  "./src/router.js",
  "./src/crypto-vault.js",
  "./src/search.js",
  "./src/telemetry.js",
  "./src/llm-service.js",
  "./src/ai-engine.js",
  "./src/corrections.js",
  "./src/training-queue.js",
  "./src/manual-boxes.js",
  "./src/pdf-library.js",
  "./src/feature-store.js",
];

self.addEventListener("install", (event) => {
  event.waitUntil(
    caches.open(CACHE_NAME).then((cache) => cache.addAll(SHELL_ASSETS)).catch(() => {})
  );
  self.skipWaiting();
});

self.addEventListener("activate", (event) => {
  event.waitUntil(
    caches.keys().then((keys) =>
      Promise.all(keys.filter((k) => k !== CACHE_NAME).map((k) => caches.delete(k)))
    )
  );
  self.clients.claim();
});

self.addEventListener("fetch", (event) => {
  const url = new URL(event.request.url);
  if (event.request.method !== "GET" || url.origin !== self.location.origin) return;

  const isAppAsset =
    url.pathname.endsWith(".js") ||
    url.pathname.endsWith(".css") ||
    url.pathname.endsWith(".html") ||
    url.pathname.endsWith(".json") ||
    url.pathname.endsWith(".webmanifest") ||
    url.pathname === "/" ||
    url.pathname.endsWith("/");

  if (isAppAsset) {
    event.respondWith(
      fetch(event.request)
        .then((res) => {
          if (res.ok) {
            const copy = res.clone();
            caches.open(CACHE_NAME).then((c) => c.put(event.request, copy));
          }
          return res;
        })
        .catch(() => caches.match(event.request))
    );
    return;
  }

  event.respondWith(
    caches.match(event.request).then((cached) => {
      const networkFetch = fetch(event.request)
        .then((res) => {
          if (res.ok) {
            const copy = res.clone();
            caches.open(CACHE_NAME).then((c) => c.put(event.request, copy));
          }
          return res;
        })
        .catch(() => cached);
      return cached || networkFetch;
    })
  );
});
