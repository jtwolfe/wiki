const { LocalIndex } = require('vectra');
const embeddings = require('@themaximalist/embeddings.js').default;
const cheerio = require('cheerio');

/* global WIKI */

let config = null;
let vectraIndex = null;
let removedPages = new Set();

// Simple concurrency limiter without external dependencies
async function mapWithConcurrency(items, limit, fn) {
  const results = new Array(items.length);
  let nextIndex = 0;
  const workers = new Array(Math.min(limit, items.length)).fill(0).map(async () => {
    while (true) {
      const i = nextIndex++;
      if (i >= items.length) break;
      results[i] = await fn(items[i], i);
    }
  });
  await Promise.all(workers);
  return results;
}

function getConfig() {
  const defaults = { indexPath: './vectra-index', model: 'Xenova/all-MiniLM-L6-v2', maxChunksPerPage: 50, maxConcurrentEmbeds: 2 };
  const appCfg = (WIKI && WIKI.data && WIKI.data.searchEngine && WIKI.data.searchEngine.config) || {};
  return Object.assign({}, defaults, appCfg);
}

function getPageHtml(page) {
  return page && (page.safeContent || page.render || page.content || '');
}

function chunkPage(page) {
  const html = getPageHtml(page);
  const $ = cheerio.load(html || '');
  const raw = $('p, h1, h2, h3, h4, h5, h6, code, pre, blockquote')
    .map((i, el) => $(el).text().trim())
    .get()
    .filter(t => t.length > 0);

  // Soft-merge smaller lines to reduce embedding overhead
  const merged = [];
  let buffer = '';
  for (const line of raw) {
    const candidate = buffer ? (buffer + ' ' + line) : line;
    if (candidate.length <= 600) {
      buffer = candidate;
    } else {
      if (buffer) merged.push(buffer);
      buffer = line;
    }
  }
  if (buffer) merged.push(buffer);

  const maxChunks = (config && config.maxChunksPerPage) || 50;
  return merged.slice(0, maxChunks);
}

async function embedChunks(chunks) {
  const limit = Math.max(1, Number((config && config.maxConcurrentEmbeds) || 2));
  return mapWithConcurrency(chunks, limit, (text) => embeddings(text, { service: 'transformers', model: config.model }));
}

async function addToVectra(pageId, chunks, vectors, pagePath) {
    for (let i = 0; i < chunks.length; i++) {
    await vectraIndex.insertItem({
        vector: vectors[i],
      metadata: { pageId, chunkIndex: i, text: chunks[i], path: pagePath }
      });
    }
  }

async function queryVectra(queryVector, topK) {
  const results = await vectraIndex.queryItems(queryVector, topK);
  if (removedPages.size > 0) {
    return results.filter(r => !removedPages.has(r.item.metadata.pageId));
  }
    return results;
  }

function extractTitleFromChunk(text) {
  const lines = (text || '').split('\n').map(l => l.trim()).filter(Boolean);
  for (const line of lines) {
    if (line.length < 100 && !/[.!?]$/.test(line)) return line;
  }
  return lines[0] ? (lines[0].length > 50 ? lines[0].slice(0, 50) + '...' : lines[0]) : 'Untitled';
}

async function indexPage(page) {
  const pageId = page.hash || page.id || page.pageId;
  const pagePath = page.path || page.destinationPath || '';
  if (removedPages.has(pageId)) removedPages.delete(pageId);
  const chunks = chunkPage(page);
  if (chunks.length === 0) return;
  const vectors = await embedChunks(chunks);
  await addToVectra(pageId, chunks, vectors, pagePath);
}

module.exports = {
  async activate() {
    config = getConfig();
    WIKI && WIKI.logger && WIKI.logger.info(`(SEARCH/VECTRA) Activating - indexPath=${config.indexPath}, model=${config.model}`);
    // Warm model once to avoid blocking first save/query
    try {
      await embeddings('warmup', { service: 'transformers', model: config.model });
      WIKI && WIKI.logger && WIKI.logger.info(`(SEARCH/VECTRA) Model ready: ${config.model}`);
    } catch (e) {
      WIKI && WIKI.logger && WIKI.logger.warn(`(SEARCH/VECTRA) Warmup failed: ${e.message || e}`);
    }
    vectraIndex = new LocalIndex(config.indexPath);
    try {
      await vectraIndex.createIndex();
      WIKI && WIKI.logger && WIKI.logger.info(`(SEARCH/VECTRA) Index created at ${config.indexPath}`);
    } catch (e) {
      if (e && e.message === 'Index already exists') {
        WIKI && WIKI.logger && WIKI.logger.info(`(SEARCH/VECTRA) Index already exists at ${config.indexPath}`);
      } else {
        throw e;
      }
    }
  },

  async deactivate() {
    vectraIndex = null;
    config = null;
    removedPages.clear();
    WIKI && WIKI.logger && WIKI.logger.info('(SEARCH/VECTRA) Deactivated');
  },

  async init() {
    if (!vectraIndex) {
      await this.activate();
    }
  },

  async query(q, opts = {}) {
    if (!vectraIndex) return { results: [], suggestions: [], totalHits: 0 };
    try {
      const qVec = await embeddings(q || '', { service: 'transformers', model: config.model });
      const limit = opts.limit || 10;
      const raw = await queryVectra(qVec, Math.max(limit * 2, 10));
      const results = raw.slice(0, limit).map((r, idx) => {
        const text = r.item.metadata.text || '';
        const path = r.item.metadata.path || '';
        const title = extractTitleFromChunk(text);
        const description = text.length > 200 ? text.slice(0, 200) + '...' : text;
        return {
          id: `${r.item.metadata.pageId}:${r.item.metadata.chunkIndex ?? idx}`,
          locale: (WIKI && WIKI.config && WIKI.config.lang && WIKI.config.lang.code) || 'en',
          path,
          title,
          description
        };
      });
      return { results, suggestions: [], totalHits: raw.length };
    } catch (e) {
      WIKI && WIKI.logger && WIKI.logger.warn('(SEARCH/VECTRA) Query error:', e.message || e);
      return { results: [], suggestions: [], totalHits: 0 };
    }
  },

  async created(page) {
    if (!vectraIndex) await this.activate();
    const safe = {
      id: page.hash || page.id,
      pageId: page.hash || page.id,
      path: page.path,
      safeContent: page.safeContent || page.render || page.content || ''
    };
    setImmediate(() => indexPage(safe).catch(e => {
      WIKI && WIKI.logger && WIKI.logger.warn('(SEARCH/VECTRA) created indexing failed:', e.message || e);
    }));
  },

  async updated(page) {
    if (!vectraIndex) await this.activate();
    const safe = {
      id: page.hash || page.id,
      pageId: page.hash || page.id,
      path: page.path,
      safeContent: page.safeContent || page.render || page.content || ''
    };
    setImmediate(() => indexPage(safe).catch(e => {
      WIKI && WIKI.logger && WIKI.logger.warn('(SEARCH/VECTRA) updated indexing failed:', e.message || e);
    }));
  },

  async deleted(page) {
    const pageId = page.hash || page.id || page.pageId;
    removedPages.add(pageId);
  },

  async renamed(page) {
    // Remove old then index new
    if (page.hash) removedPages.add(page.hash);
    if (!vectraIndex) await this.activate();
    const safe = {
      id: page.destinationHash || page.id,
      pageId: page.destinationHash || page.id,
      path: page.destinationPath || page.path,
      safeContent: page.safeContent || page.render || page.content || ''
    };
    setImmediate(() => indexPage(safe).catch(e => {
      WIKI && WIKI.logger && WIKI.logger.warn('(SEARCH/VECTRA) renamed indexing failed:', e.message || e);
    }));
  },

  async rebuild() {
    if (!vectraIndex) await this.activate();
    // Clear existing index by recreating directory
    const fs = require('fs');
    const path = require('path');
    const indexPath = path.resolve(config.indexPath);
    if (fs.existsSync(indexPath)) fs.rmSync(indexPath, { recursive: true, force: true });
    vectraIndex = new LocalIndex(config.indexPath);
    await vectraIndex.createIndex();
    removedPages.clear();

    WIKI && WIKI.logger && WIKI.logger.info('(SEARCH/VECTRA) Rebuilding index...');
    const rows = await WIKI.models.knex
      .column({ hash: 'hash' }, 'path', { localeCode: 'localeCode' }, 'title', 'description', 'render')
      .select()
      .from('pages')
      .where({ isPublished: true, isPrivate: false });

    for (const row of rows) {
      await indexPage({ id: row.hash, path: row.path, safeContent: row.render });
    }
    WIKI && WIKI.logger && WIKI.logger.info('(SEARCH/VECTRA) Rebuild completed.');
  }
};