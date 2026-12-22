/* Garde l'app ouvrable sans réseau (toujours la version en ligne d'abord, pour les mises à jour)
   et garde une copie des images générées : RunComfy les efface après 7 jours. */
const CACHE = "studio-v6", IMAGES = "studio-images";
const SHELL = ["./", "./index.html", "./core.js", "./modeles.json", "./manifest.webmanifest", "./icon-192.png", "./icon-512.png"];
self.addEventListener("install", e => { e.waitUntil(caches.open(CACHE).then(c => c.addAll(SHELL))); self.skipWaiting(); });
self.addEventListener("activate", e => {
  e.waitUntil(caches.keys().then(k => Promise.all(k.filter(x => x !== CACHE && x !== IMAGES).map(x => caches.delete(x)))));
  self.clients.claim();
});
self.addEventListener("fetch", e => {
  const q = e.request, u = new URL(q.url);
  if (q.method !== "GET") return;
  if (u.origin !== location.origin) {
    if (q.destination !== "image") return;
    // Image RunComfy : la copie gardée d'abord, sinon on la télécharge et on la garde.
    e.respondWith(caches.open(IMAGES).then(async c => {
      const hit = await c.match(q.url);
      if (hit) return hit;
      const r = await fetch(q);
      if (r.ok || r.type === "opaque") c.put(q.url, r.clone()).catch(() => {});
      return r;
    }));
    return;
  }
  e.respondWith(fetch(q).then(r => {
    if (r.ok) { const copy = r.clone(); caches.open(CACHE).then(c => c.put(q, copy)); }
    return r;
  }).catch(() => caches.match(q, { ignoreSearch: true })));
});

/* Toucher la notification « image prête » ramène dans l'app. */
self.addEventListener("notificationclick", e => {
  e.notification.close();
  e.waitUntil(self.clients.matchAll({ type: "window", includeUncontrolled: true }).then(list => {
    const c = list.find(x => new URL(x.url).pathname.startsWith(new URL(self.registration.scope).pathname));
    return c ? c.focus() : self.clients.openWindow(self.registration.scope);
  }));
});
