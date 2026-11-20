import { defineConfig, loadEnv } from 'vite'
import react from '@vitejs/plugin-react'

// Public pages a search engine may index. Everything else is either
// session-specific (/browse) or starts a LIVE SCRAPE when opened (/product/...),
// which a crawler must never trigger.
const INDEXABLE = ['/', '/methodology', '/privacy', '/terms', '/shortcut']

// SITE_URL (e.g. https://truthified.example) is the deployed origin, used for
// absolute link-preview image URLs, the sitemap and robots.txt. Unset (local
// dev, or a build not yet deployed), those URLs stay relative and no sitemap
// is emitted -- a sitemap must list absolute URLs.
function seo(siteUrl) {
  const origin = (siteUrl || '').replace(/\/+$/, '')
  const robots = [
    'User-agent: *',
    'Allow: /$',
    'Allow: /methodology',
    'Allow: /assets/',
    'Allow: /og-image.png',
    '# Product pages start a live scrape when opened; browse is per-session history.',
    'Disallow: /product/',
    'Disallow: /browse',
    'Disallow: /api/',
    ...(origin ? ['', `Sitemap: ${origin}/sitemap.xml`] : []),
    '',
  ].join('\n')
  return {
    name: 'truthified-seo',
    transformIndexHtml: html => html.replaceAll('%SITE_URL%', origin),
    configureServer(server) {
      server.middlewares.use('/robots.txt', (_req, res) => {
        res.setHeader('Content-Type', 'text/plain')
        res.end(robots)
      })
    },
    generateBundle() {
      this.emitFile({ type: 'asset', fileName: 'robots.txt', source: robots })
      if (origin) {
        const today = new Date().toISOString().slice(0, 10)
        const urls = INDEXABLE.map(p =>
          `  <url><loc>${origin}${p}</loc><lastmod>${today}</lastmod></url>`).join('\n')
        this.emitFile({
          type: 'asset', fileName: 'sitemap.xml',
          source: `<?xml version="1.0" encoding="UTF-8"?>\n<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">\n${urls}\n</urlset>\n`,
        })
      }
    },
  }
}

// The API runs on 8000. Proxying /api in dev means the frontend never needs to
// know the backend's host, and there is no CORS story to explain during a demo.
export default defineConfig(({ mode }) => {
  const env = loadEnv(mode, process.cwd(), '')
  return {
    plugins: [
      react(),
      seo(env.SITE_URL),
    ],
    server: {
      port: 5173,
      proxy: { '/api': { target: 'http://127.0.0.1:8000', changeOrigin: true } },
    },
  }
})
