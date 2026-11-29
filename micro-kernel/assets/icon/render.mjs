// Render heihachi.svg at every Windows icon size, plus a preview sheet.
//   node render.mjs heihachi.svg png   then   python make_ico.py
// Uses the Playwright that the spectacular checkout installs.
import { readFileSync, writeFileSync, mkdirSync } from 'node:fs';
import { join } from 'node:path';
import { createRequire } from 'node:module';

const require = createRequire('C:/Users/kunda/Documents/vision/spectacular/package.json');
const { chromium } = require('playwright');
const [svgPath, outDir] = process.argv.slice(2);
const svg = readFileSync(svgPath, 'utf8');
const sizes = [16, 20, 24, 32, 40, 48, 64, 128, 256];
mkdirSync(outDir, { recursive: true });

const browser = await chromium.launch();
const page = await browser.newPage();
for (const s of sizes) {
  await page.setViewportSize({ width: s, height: s });
  await page.setContent(`<html><body style="margin:0;background:transparent">${svg.replace('width="256" height="256"', `width="${s}" height="${s}"`)}</body></html>`);
  writeFileSync(join(outDir, `icon-${s}.png`), await page.screenshot({ omitBackground: true, clip: { x: 0, y: 0, width: s, height: s } }));
}
// preview: each size at 1:1 on dark and light, plus a 4x zoom of 32
const imgs = sizes.map((s) => `<img src="data:image/png;base64,${readFileSync(join(outDir, `icon-${s}.png`)).toString('base64')}" width="${s}" height="${s}">`).join(' ');
const zoom = `<img src="data:image/png;base64,${readFileSync(join(outDir, 'icon-32.png')).toString('base64')}" width="128" height="128" style="image-rendering:pixelated">`;
await page.setViewportSize({ width: 900, height: 700 });
await page.setContent(`<html><body style="margin:0;font:12px sans-serif">
  <div style="background:#1e1e1e;padding:16px;display:flex;gap:12px;align-items:flex-end">${imgs}</div>
  <div style="background:#f3f3f3;padding:16px;display:flex;gap:12px;align-items:flex-end">${imgs}</div>
  <div style="background:#2d4a6e;padding:16px;display:flex;gap:24px;align-items:flex-end">${zoom} <span style="color:#fff">32 px at 4x</span></div>
</body></html>`);
await page.screenshot({ path: join(outDir, 'preview.png'), fullPage: true });
await browser.close();
console.log('ok');
