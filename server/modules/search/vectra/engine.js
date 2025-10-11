const { LocalIndex } = require('vectra');
const embeddings = require('@themaximalist/embeddings.js').default;
const cheerio = require('cheerio');

/* global WIKI */

// Polyfill fetch for Node < 18
try { if (typeof fetch === 'undefined') { global.fetch = require('undici').fetch; } } catch (e) { /* ignore */ }

// Logging helper function for consistent formatting
function log(level, message, data = null) {
  if (WIKI && WIKI.logger && WIKI.logger[level]) {
    const msg = `(SEARCH/VECTRA) ${message}`;
    if (data) {
      WIKI.logger[level](msg, data);
    } else {
      WIKI.logger[level](msg);
    }
  }
}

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
  const defaults = {
    indexPath: './vectra-index',
    model: 'Xenova/all-MiniLM-L6-v2',
    maxChunksPerPage: 50,
    maxConcurrentEmbeds: 2,
    warmupEnabled: true,
    embeddingProvider: 'transformers',
    openaiModel: 'text-embedding-3-small',
    mistralModel: 'mistral-embed',
    openaiBaseUrl: '',
    ollamaBaseUrl: 'http://localhost:11434',
    ollamaModel: 'nomic-embed-text'
  };
  const appCfg = (WIKI && WIKI.data && WIKI.data.searchEngine && WIKI.data.searchEngine.config) || {};
  const cfg = Object.assign({}, defaults, appCfg);
  cfg.openaiApiKey = appCfg.openaiApiKey || process.env.OPENAI_API_KEY || '';
  cfg.mistralApiKey = appCfg.mistralApiKey || process.env.MISTRAL_API_KEY || '';
  cfg.httpTimeoutMs = Number(appCfg.httpTimeoutMs || 15000);
  return cfg;
}

function getEmbeddingOptions() {
  const provider = (config && config.embeddingProvider) || 'transformers';
  if (provider === 'openai') {
    return { service: 'openai', model: (config && config.openaiModel) || 'text-embedding-3-small', apiKey: (config && config.openaiApiKey) || process.env.OPENAI_API_KEY || '', baseURL: config.openaiBaseUrl || undefined };
  }
  if (provider === 'openaiCompatible') {
    return { service: 'openaiCompatible', model: (config && config.openaiModel) || 'text-embedding-3-small', apiKey: (config && config.openaiApiKey) || process.env.OPENAI_API_KEY || '', baseURL: config.openaiBaseUrl || 'http://localhost:8000/v1' };
  }
  if (provider === 'mistral') {
    return {
      service: 'mistral',
      model: (config && config.mistralModel) || 'mistral-embed',
      apiKey: (config && config.mistralApiKey) || process.env.MISTRAL_API_KEY || ''
    };
  }
  if (provider === 'ollama') {
    return { service: 'ollama', model: (config && config.ollamaModel) || 'nomic-embed-text', baseURL: config.ollamaBaseUrl || 'http://localhost:11434' };
  }
  return {
    service: 'transformers',
    model: (config && config.model) || 'Xenova/all-MiniLM-L6-v2'
  };
}

function normalizeBaseUrl(raw) {
  let url = String(raw || '').trim();
  if (url && !/^https?:\/\//i.test(url)) url = `http://${url}`;
  url = url.replace(/\/+$/, ''); // strip trailing slash
  url = url.replace(/\/api(?:\/embeddings)?$/i, ''); // strip /api or /api/embeddings suffix
  return url;
}

async function httpJson(url, init) {
  const started = Date.now();
  const AbortCtrl = global.AbortController || require('abort-controller');
  const ac = new AbortCtrl();
  const id = setTimeout(() => ac.abort(), Math.max(1000, Number((config && config.httpTimeoutMs) || 15000)));
  try {
    const res = await fetch(url, { signal: ac.signal, ...init });
    if (!res.ok) {
      const body = await res.text().catch(() => '');
      throw new Error(`HTTP ${res.status} ${res.statusText} - ${body.slice(0, 300)}`);
    }
    return await res.json();
  } catch (e) {
    log('error', `HTTP request failed to ${url} after ${Date.now() - started}ms: ${e.message}`);
    throw e;
  } finally {
    clearTimeout(id);
  }
}

function getEmbedder() {
  const opts = getEmbeddingOptions();
  if (opts.service === 'transformers' || opts.service === 'openai' || opts.service === 'mistral') {
    return (text) => embeddings(text, opts);
  }
  if (opts.service === 'openaiCompatible') {
    const base = normalizeBaseUrl(opts.baseURL || 'http://localhost:8000');
    const url = `${base}/v1/embeddings`;
    return async (text) => {
      const started = Date.now();
      const payload = { model: opts.model, input: text };
      log('debug', `OpenAI-compatible POST ${url} model=${opts.model} len=${text ? text.length : 0}`);
      const json = await httpJson(url, {
        method: 'POST',
        headers: {
          'content-type': 'application/json',
          ...(opts.apiKey ? { Authorization: `Bearer ${opts.apiKey}` } : {})
        },
        body: JSON.stringify(payload)
      });
      if (!json.data || !json.data[0] || !json.data[0].embedding) throw new Error('Invalid embeddings response');
      log('info', `OpenAI-compatible embeddings OK in ${Date.now() - started}ms (dim=${json.data[0].embedding.length})`);
      return json.data[0].embedding;
    };
  }
  if (opts.service === 'ollama') {
    const base = normalizeBaseUrl(opts.baseURL || 'http://localhost:11434');
    const url = `${base}/api/embed`;
    return async (text) => {
      const started = Date.now();
      const payload = { model: opts.model, input: text };
      log('debug', `Ollama POST ${url} model=${opts.model} len=${text ? text.length : 0}`);
      const json = await httpJson(url, {
        method: 'POST',
        headers: { 'content-type': 'application/json' },
        body: JSON.stringify(payload)
      });
      if (!json.embeddings || !Array.isArray(json.embeddings) || !json.embeddings[0]) {
        throw new Error('Invalid Ollama embeddings response');
      }
      const vec = json.embeddings[0];
      if (!Array.isArray(vec)) throw new Error('Ollama embedding is not an array');
      log('info', `Ollama embeddings OK in ${Date.now() - started}ms (dim=${vec.length})`);
      return vec;
    };
  }
  return (text) => embeddings(text, opts);
}

function getPageHtml(page) {
  return page && (page.safeContent || page.render || page.content || '');
}

function chunkPage(page) {
  log('debug', `Starting chunking for page: ${page.path || 'unknown'}`);
  const html = getPageHtml(page);
  log('debug', `Extracted HTML content length: ${html ? html.length : 0} characters`);
  const $ = cheerio.load(html || '');
  let raw = $('p, h1, h2, h3, h4, h5, h6, code, pre, blockquote')
    .map((i, el) => $(el).text().trim())
    .get()
    .filter(t => t.length > 0);

  if (raw.length === 0) {
    const plain = $.root().text().trim() || (html || '').trim();
    if (plain) {
      raw = plain
        .split(/\n{2,}|(?<=\.)\s+(?=[A-Z(])/g)
        .map(s => s.trim())
        .filter(Boolean);
      log('info', `Fallback chunking produced ${raw.length} chunks from plain text`);
    }
  }

  log('debug', `Extracted ${raw.length} raw text chunks from content`);

  // If a single paragraph exceeds 512 chars, split with 32-char overlap
  function splitWithOverlap(text, size = 512, overlap = 32) {
    if (!text || text.length <= size) return [text];
    const step = Math.max(1, size - overlap);
    const out = [];
    for (let i = 0; i < text.length; i += step) {
      const chunk = text.slice(i, i + size);
      if (!chunk) break;
      out.push(chunk);
      if (i + size >= text.length) break;
    }
    return out;
  }

  const units = [];
  for (const t of raw) {
    const parts = splitWithOverlap(t, 512, 32);
    for (const p of parts) units.push(p);
  }

  // Soft-merge smaller lines to reduce embedding overhead
  const merged = [];
  let buffer = '';
  for (const line of units) {
    const candidate = buffer ? (buffer + ' ' + line) : line;
    if (candidate.length <= 512) {
      buffer = candidate;
    } else {
      if (buffer) merged.push(buffer);
      buffer = line;
    }
  }
  if (buffer) merged.push(buffer);

  const maxChunksCfg = Number((config && config.maxChunksPerPage) || 50);
  const finalChunks = (maxChunksCfg > 0) ? merged.slice(0, maxChunksCfg) : merged;

  if (maxChunksCfg > 0 && finalChunks.length < merged.length) {
    log('info', `Truncated chunks from ${merged.length} to ${finalChunks.length} due to maxChunksPerPage limit`);
  }

  log('debug', `Final merged chunks count: ${finalChunks.length}`);
  return finalChunks;
}

async function embedChunks(chunks) {
  const limit = Math.max(1, Number((config && config.maxConcurrentEmbeds) || 2));
  const opts = getEmbeddingOptions();
  const embedder = getEmbedder();
  log('debug', `Starting embedding for ${chunks.length} chunks with concurrency limit: ${limit} using ${opts.service}:${opts.model}`);
  const result = await mapWithConcurrency(chunks, limit, (text) => embedder(text));
  log('debug', `Successfully embedded ${result.length} chunks`);
  return result;
}

async function addToVectra(pageId, chunks, vectors, pagePath) {
  log('debug', `Adding ${chunks.length} items to Vectra index for pageId: ${pageId}, path: ${pagePath}`);

  for (let i = 0; i < chunks.length; i++) {
    await vectraIndex.insertItem({
      vector: vectors[i],
      metadata: { pageId, chunkIndex: i, text: chunks[i], path: pagePath }
    });

    // Log progress for large batches
    if (chunks.length > 10 && (i + 1) % 10 === 0) {
      log('debug', `Inserted ${i + 1}/${chunks.length} items for pageId: ${pageId}`);
    }
  }

  log('info', `Successfully inserted ${chunks.length} items to Vectra index for pageId: ${pageId}`);
}

async function queryVectra(queryVector, topK) {
  log('debug', `Querying Vectra with topK: ${topK}, removedPages size: ${removedPages.size}`);
  const results = await vectraIndex.queryItems(queryVector, topK);
  log('debug', `Raw query results count: ${results.length}`);

  if (removedPages.size > 0) {
    const filtered = results.filter(r => !removedPages.has(r.item.metadata.pageId));
    log('debug', `Filtered results count after removing deleted pages: ${filtered.length}`);
    return filtered;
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

  log('debug', `Starting indexing for pageId: ${pageId}, path: ${pagePath}`);

  try {
    if (removedPages.has(pageId)) {
      removedPages.delete(pageId);
      log('info', `Restored pageId ${pageId} from removedPages set`);
    }

    const chunks = chunkPage(page);
    if (chunks.length === 0) {
      log('warn', `No chunks produced for pageId: ${pageId}, path: ${pagePath} - skipping indexing`);
      return 0;
    }

    const vectors = await embedChunks(chunks);
    await addToVectra(pageId, chunks, vectors, pagePath);

    log('info', `Successfully indexed pageId: ${pageId} with ${chunks.length} chunks and ${vectors.length} vectors`);
    return chunks.length;
  } catch (error) {
    log('error', `Failed to index pageId: ${pageId}, path: ${pagePath}`, {
      error: error.message,
      stack: error.stack
    });
    throw error;
  }
}

// Retry helper to wait for a condition with backoff
async function retryUntil(execFn, isReady, timeoutMs = 2000, intervalMs = 100) {
  const start = Date.now();
  let last;
  // eslint-disable-next-line no-constant-condition
  while (true) {
    last = await execFn();
    try {
      if (isReady(last)) return last;
    } catch (e) {
      // ignore predicate errors and keep retrying
    }
    if (Date.now() - start >= timeoutMs) return last;
    await new Promise(r => setTimeout(r, intervalMs));
  }
}

// Load latest rendered HTML from DB to avoid indexing pre-render payloads
async function loadRenderedPage(page) {
  const pageId = page.hash || page.id || page.pageId;
  if (!pageId) return page;

  const fetchRow = async () => {
    try {
      return await WIKI.models.knex
        .first('hash', 'path', 'render')
        .from('pages')
        .where({ hash: pageId });
    } catch (e) {
      log('warn', `DB fetch failed for ${pageId}: ${e.message}`);
      return null;
    }
  };

  const row = await retryUntil(fetchRow, r => r && r.render && r.render.length > 0);
  if (row && row.render) {
    return {
      id: row.hash,
      pageId: row.hash,
      path: row.path,
      safeContent: row.render
    };
  }

  // Fallback to provided payload if DB fetch failed or missing
  return {
    id: page.hash || page.id,
    pageId: page.hash || page.id,
    path: page.path,
    safeContent: page.safeContent || page.render || page.content || ''
  };
}

module.exports = {
  async activate() {
    config = getConfig();
    const opts = getEmbeddingOptions();
    const embedder = getEmbedder();
    log('info', `Activating - indexPath=${config.indexPath}, provider=${opts.service}, model=${opts.model}`);
    log('debug', 'Full config object:', config);

    // Warm model once to avoid blocking first save/query (optional)
    if (config.warmupEnabled) {
      const warmupStart = Date.now();
      try {
        await embedder('warmup');
        const warmupDuration = Date.now() - warmupStart;
        log('info', `Model ready: provider=${opts.service}, model=${opts.model} (warmup took ${warmupDuration}ms)`);
      } catch (e) {
        const warmupDuration = Date.now() - warmupStart;
        log('warn', `Warmup failed after ${warmupDuration}ms for provider=${opts.service}, model=${opts.model}: ${e.message || e}`);
      }
    } else {
      log('info', `Warmup disabled by config. Using provider=${opts.service}, model=${opts.model}`);
    }

    vectraIndex = new LocalIndex(config.indexPath);
    try {
      await vectraIndex.createIndex();
      log('info', `Index created at ${config.indexPath}`);
    } catch (e) {
      if (e && e.message === 'Index already exists') {
        log('info', `Index already exists at ${config.indexPath}`);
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
      log('info', 'Vectra index not initialized, triggering activation from init');
      await this.activate();
    } else {
      log('debug', 'Vectra index already initialized, skipping activation');
    }
  },

  async query(q, opts = {}) {
    if (!vectraIndex) return { results: [], suggestions: [], totalHits: 0 };

    const startTime = Date.now();
    log('debug', `Starting query: "${q}", opts:`, opts);

    try {
      const embOpts = getEmbeddingOptions();
      const embedder = getEmbedder();
      const qVec = await embedder(q || '');
      const maxHits = (WIKI && WIKI.config && WIKI.config.search && WIKI.config.search.maxHits) || 50;
      const topK = Math.max(maxHits * 2, 10);
      const raw = await queryVectra(qVec, topK);
      const mapped = raw.map((r, idx) => {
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
      const results = mapped.slice(0, maxHits);

      const duration = Date.now() - startTime;
      log('info', `Query completed in ${duration}ms: returned ${results.length} results (raw: ${raw.length}, maxHits: ${maxHits})`);

      return { results, suggestions: [], totalHits: results.length };
    } catch (e) {
      const duration = Date.now() - startTime;
      log('error', `Query failed after ${duration}ms`, {
        query: q,
        error: e.message,
        stack: e.stack
      });
      return { results: [], suggestions: [], totalHits: 0 };
    }
  },

  async created(page) {
    log('info', `Received created event for page: ${page.path || 'unknown'}, hash: ${page.hash || page.id}, content length: ${(page.safeContent || page.render || page.content || '').length}`);

    if (!vectraIndex) await this.activate();
    setImmediate(async () => {
      try {
        const safe = await loadRenderedPage(page);
        const inserted = await indexPage(safe);
        if (inserted > 0) {
          log('info', `Successfully indexed created page: ${safe.path}`);
        } else {
          log('warn', `Created page produced no indexable content: ${safe.path}`);
        }
      } catch (e) {
        log('error', `Indexing failed for created page ${page.path}`, {
          error: e.message,
          stack: e.stack
        });
      }
    });
  },

  async updated(page) {
    log('info', `Received updated event for page: ${page.path || 'unknown'}, hash: ${page.hash || page.id}, content length: ${(page.safeContent || page.render || page.content || '').length}`);

    if (!vectraIndex) await this.activate();
    setImmediate(async () => {
      try {
        const safe = await loadRenderedPage(page);
        // hard-delete previous vectors for this page before re-indexing
        const pageId = safe.pageId;
        try {
          const items = await vectraIndex.listItems();
          let deleted = 0;
          for (const it of items) {
            if (it.metadata && it.metadata.pageId === pageId) {
              await vectraIndex.deleteItem(it.id);
              deleted++;
            }
          }
          if (deleted > 0) log('info', `Deleted ${deleted} old vectors before updating pageId: ${pageId}`);
        } catch (delErr) {
          log('warn', `Failed deleting old vectors for pageId ${pageId}: ${delErr.message}`);
        }

        const inserted = await indexPage(safe);
        if (inserted > 0) {
          log('info', `Successfully indexed updated page: ${safe.path}`);
        } else {
          log('warn', `Updated page produced no indexable content: ${safe.path}`);
        }
      } catch (e) {
        log('error', `Indexing failed for updated page ${page.path}`, {
          error: e.message,
          stack: e.stack
        });
      }
    });
  },

  async deleted(page) {
    const pageId = page.hash || page.id || page.pageId;
    log('info', `Received deleted event for pageId: ${pageId}, path: ${page.path || 'unknown'}`);
    removedPages.add(pageId);
    log('info', `Added pageId ${pageId} to removedPages set. Current removedPages size: ${removedPages.size}`);

    // Hard delete from Vectra to avoid stale results
    try {
      if (!vectraIndex) await this.activate();
      const items = await vectraIndex.listItems();
      let deletedCount = 0;
      for (const item of items) {
        if (item.metadata && item.metadata.pageId === pageId) {
          await vectraIndex.deleteItem(item.id);
          deletedCount++;
        }
      }
      log('info', `Hard-deleted ${deletedCount} vectors for pageId: ${pageId}`);
    } catch (e) {
      log('warn', `Hard-delete failed for pageId ${pageId}: ${e.message}`);
    }
  },

  async renamed(page) {
    log('info', `Received renamed event - old path: ${page.path || 'unknown'}, old hash: ${page.hash || 'unknown'}, new path: ${page.destinationPath || 'unknown'}, new hash: ${page.destinationHash || 'unknown'}`);

    // Remove old then index new
    if (page.hash) {
      removedPages.add(page.hash);
      log('info', `Added old pageId ${page.hash} to removedPages set`);
      // Hard delete old vectors for old hash
      try {
        if (!vectraIndex) await this.activate();
        const items = await vectraIndex.listItems();
        let deletedCount = 0;
        for (const item of items) {
          if (item.metadata && item.metadata.pageId === page.hash) {
            await vectraIndex.deleteItem(item.id);
            deletedCount++;
          }
        }
        if (deletedCount > 0) log('info', `Hard-deleted ${deletedCount} vectors for old pageId: ${page.hash}`);
      } catch (e) {
        log('warn', `Hard-delete for old pageId ${page.hash} failed: ${e.message}`);
      }
    }

    if (!vectraIndex) await this.activate();
    setImmediate(async () => {
      try {
        const safe = await loadRenderedPage({
          hash: page.destinationHash || page.id,
          id: page.destinationHash || page.id,
          path: page.destinationPath || page.path
        });
        const inserted = await indexPage(safe);
        if (inserted > 0) {
          log('info', `Successfully indexed renamed page: ${safe.path}`);
        } else {
          log('warn', `Renamed page produced no indexable content: ${safe.path}`);
        }
      } catch (e) {
        log('error', `Indexing failed for renamed page ${page.destinationPath || page.path}`, {
          error: e.message,
          stack: e.stack
        });
      }
    });
  },

  async rebuild() {
    const rebuildStart = Date.now();
    log('info', 'Starting rebuild operation...');

    if (!vectraIndex) await this.activate();

    // Clear existing index by recreating directory
    const fs = require('fs');
    const path = require('path');
    const indexPath = path.resolve(config.indexPath);
    if (fs.existsSync(indexPath)) {
      fs.rmSync(indexPath, { recursive: true, force: true });
      log('info', `Cleared existing index directory: ${indexPath}`);
    }

    vectraIndex = new LocalIndex(config.indexPath);
    await vectraIndex.createIndex();
    removedPages.clear();
    log('info', 'Created fresh index and cleared removedPages set');

    log('info', 'Fetching pages from database...');
    const rows = await WIKI.models.knex
      .column({ hash: 'hash' }, 'path', { localeCode: 'localeCode' }, 'title', 'description', 'render')
      .select()
      .from('pages')
      .where({ isPublished: true, isPrivate: false });

    log('info', `Found ${rows.length} published pages to index`);

    let successCount = 0;
    let errorCount = 0;

    for (let i = 0; i < rows.length; i++) {
      const row = rows[i];
      try {
        await indexPage({ id: row.hash, path: row.path, safeContent: row.render });
        successCount++;

        // Log progress every 10 pages
        if ((i + 1) % 10 === 0) {
          log('info', `Rebuild progress: ${i + 1}/${rows.length} pages indexed (${successCount} success, ${errorCount} errors)`);
        }
      } catch (error) {
        errorCount++;
        log('error', `Failed to index page ${i + 1}/${rows.length}: ${row.path}`, {
          error: error.message,
          stack: error.stack
        });
        // Continue with next page instead of stopping rebuild
      }
    }

    const rebuildDuration = Date.now() - rebuildStart;
    log('info', `Rebuild completed in ${rebuildDuration}ms: ${successCount} pages indexed successfully, ${errorCount} errors`);
  }
};
