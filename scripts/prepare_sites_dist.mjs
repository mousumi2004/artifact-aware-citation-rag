import { copyFileSync, mkdirSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

mkdirSync(join('dist', 'server'), { recursive: true });
mkdirSync(join('dist', '.openai'), { recursive: true });
copyFileSync(join('.openai', 'hosting.json'), join('dist', '.openai', 'hosting.json'));

writeFileSync(
  join('dist', 'server', 'index.js'),
  `import { readFile } from 'node:fs/promises';
import { extname, join, normalize } from 'node:path';

const contentTypes = {
  '.html': 'text/html; charset=utf-8',
  '.js': 'text/javascript; charset=utf-8',
  '.css': 'text/css; charset=utf-8',
  '.json': 'application/json; charset=utf-8',
  '.png': 'image/png',
  '.jpg': 'image/jpeg',
  '.jpeg': 'image/jpeg',
  '.svg': 'image/svg+xml',
  '.ico': 'image/x-icon'
};

export default {
  async fetch(request) {
    const url = new URL(request.url);
    let pathname = decodeURIComponent(url.pathname);
    if (pathname === '/') pathname = '/index.html';
    const safePath = normalize(pathname).replace(/^([.][.][/\\\\])+/, '');
    const filePath = join(process.cwd(), 'dist', safePath);
    try {
      const body = await readFile(filePath);
      return new Response(body, {
        headers: { 'content-type': contentTypes[extname(filePath)] || 'application/octet-stream' }
      });
    } catch {
      const body = await readFile(join(process.cwd(), 'dist', 'index.html'));
      return new Response(body, { headers: { 'content-type': 'text/html; charset=utf-8' } });
    }
  }
};
`,
  'utf8',
);
