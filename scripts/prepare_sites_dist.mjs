import { copyFileSync, mkdirSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

mkdirSync(join('dist', 'server'), { recursive: true });
mkdirSync(join('dist', '.openai'), { recursive: true });
copyFileSync(join('.openai', 'hosting.json'), join('dist', '.openai', 'hosting.json'));

writeFileSync(
  join('dist', 'server', 'index.js'),
  `
export default {
  async fetch(request, env) {
    const response = await env.ASSETS.fetch(request);
    if (response.status !== 404) {
      return response;
    }

    const url = new URL(request.url);
    url.pathname = '/index.html';
    return env.ASSETS.fetch(new Request(url, request));
  }
};
`,
  'utf8',
);
