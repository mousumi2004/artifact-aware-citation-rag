import { copyFileSync, mkdirSync, readFileSync, readdirSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

mkdirSync(join('dist', 'server'), { recursive: true });
mkdirSync(join('dist', '.openai'), { recursive: true });
copyFileSync(join('.openai', 'hosting.json'), join('dist', '.openai', 'hosting.json'));

const assetsDir = join('dist', 'assets');
const cssFile = readdirSync(assetsDir).find((name) => name.endsWith('.css'));
const jsFile = readdirSync(assetsDir).find((name) => name.endsWith('.js'));
const css = cssFile ? readFileSync(join(assetsDir, cssFile), 'utf8') : '';
const js = jsFile ? readFileSync(join(assetsDir, jsFile), 'utf8') : '';
const html = `<!doctype html>
<html lang="en">
  <head>
    <meta charset="UTF-8" />
    <meta name="viewport" content="width=device-width, initial-scale=1.0" />
    <title>Artifact-Aware Citation RAG</title>
    <style>${css}</style>
  </head>
  <body>
    <div id="root"></div>
    <script type="module">${js}</script>
  </body>
</html>`;

writeFileSync(
  join('dist', 'server', 'index.js'),
  `const html = ${JSON.stringify(html)};

export default {
  async fetch() {
    return new Response(html, {
      headers: {
        "content-type": "text/html; charset=utf-8",
        "cache-control": "public, max-age=300"
      }
    });
  }
};
`,
  'utf8',
);
