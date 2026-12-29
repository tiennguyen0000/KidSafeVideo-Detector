import assert from 'node:assert/strict';
import { test } from 'node:test';
import { classifyVideos, searchVideos } from '../src/lib/inferenceSession.ts';
import { normalizeSearchVideos, selectVideoType } from '../src/lib/domain.ts';

const video = id => ({ id: `yt_${id}`, video_id: id, title: id, videoUrl: `https://www.youtube.com/watch?v=${id}`, platform: 'youtube-shorts' });
const safe = { status: 'completed', prediction: 'Safe', confidence: .95, source: 'inference_cache' };
const deferred = () => { let resolve; const promise = new Promise(r => { resolve = r; }); return { promise, resolve }; };
const tick = () => new Promise(resolve => setImmediate(resolve));
async function until(condition) { for (let n = 0; n < 100; n++) { if (condition()) return; await tick(); } assert.fail('Expected state was never published'); }
function fixture(overrides = {}) {
  const controller = new AbortController();
  const state = { videos: [], predictions: {}, phases: [], errors: [], order: [] };
  const api = {
    search: async () => ({ status: 'searching', dag_run_id: 'search-1' }),
    searchResult: async () => ({ status: 'completed', videos: [] }),
    prediction: async () => ({ status: 'pending' }),
    batch: async () => ({ existing_predictions: [], queued_videos: [] }),
    ...overrides,
  };
  return { controller, state, api, session: {
    api, mode: 'ultra_light', signal: controller.signal, maxPredictionPolls: 3, maxSearchPolls: 4,
    wait: async (_ms, signal) => { await tick(); if (signal.aborted) throw new Error('cancelled'); },
    events: {
      videos: videos => { state.videos = videos; state.order.push('list'); },
      prediction: (id, prediction) => { state.predictions[id] = prediction; state.order.push(`${id}:${prediction.status}`); },
      phase: phase => state.phases.push(phase), error: error => state.errors.push(error),
    },
  } };
}

test('real Shorts-only search stays visible in All and does not disappear in the regular tab', () => {
  const videos = Array.from({ length: 12 }, (_, i) => video(`short-${i}`));
  assert.equal(selectVideoType(videos, 'all').videos.length, 12);
  const selected = selectVideoType(videos, 'regular');
  assert.equal(selected.videos.length, 12); assert.equal(selected.usedFallback, true);
  assert.equal(selectVideoType(videos, 'short').usedFallback, false);
});

test('list and cached predictions publish before a slow batch request returns', async () => {
  const gate = deferred(); let queued;
  const f = fixture({
    searchResult: async () => ({ status: 'completed', videos: [video('cached'), video('new')] }),
    prediction: async id => id === 'yt_cached' ? safe : { status: 'pending' },
    batch: async videos => { queued = videos; return gate.promise; },
  });
  const running = searchVideos('Doraemon', 'all', f.session);
  await until(() => queued);
  assert.equal(f.state.videos.length, 2);
  assert.equal(f.state.order[0], 'list');
  assert.equal(f.state.predictions.yt_cached.prediction, 'Safe');
  assert.deepEqual(queued.map(v => v.id), ['yt_new']);
  gate.resolve({ failed_videos: [{ video_id: 'yt_new', status: 'error', message: 'Download unavailable' }] });
  await running;
  assert.equal(f.state.predictions.yt_cached.status, 'completed');
  assert.equal(f.state.predictions.yt_new.status, 'error');
  assert.equal(f.state.phases.at(-1), 'idle');
});

test('all cache hits unlock immediately without starting downloads', async () => {
  let batches = 0;
  const f = fixture({ prediction: async (_id, mode) => { assert.equal(mode, 'balanced'); return safe; }, batch: async () => { batches++; return {}; } });
  f.session.mode = 'balanced';
  await classifyVideos([video('a'), video('b')], f.session);
  assert.equal(batches, 0); assert.equal(f.state.predictions.yt_a.status, 'completed');
});

test('enqueue failure preserves cached results and marks only uncached cards as failed', async () => {
  const f = fixture({ prediction: async id => id === 'yt_a' ? safe : { status: 'pending' }, batch: async () => { throw new Error('Airflow unavailable'); } });
  await classifyVideos([video('a'), video('b')], f.session);
  assert.equal(f.state.predictions.yt_a.status, 'completed');
  assert.equal(f.state.predictions.yt_b.status, 'error');
  assert.equal(f.state.errors[0], 'Airflow unavailable');
});

test('one completed video publishes while a sibling prediction request is still running', async () => {
  const slow = deferred(); const calls = {};
  const f = fixture({
    prediction: async id => { calls[id] = (calls[id] || 0) + 1; if (calls[id] === 1) return { status: 'pending' }; return id === 'yt_slow' ? slow.promise : safe; },
    batch: async () => ({ queued_videos: ['yt_slow', 'yt_fast'] }),
  });
  const running = classifyVideos([video('slow'), video('fast')], f.session);
  await until(() => f.state.predictions.yt_fast?.status === 'completed');
  assert.equal(f.state.predictions.yt_slow.status, 'pending');
  slow.resolve({ status: 'error', message: 'YouTube unavailable' }); await running;
  assert.equal(f.state.predictions.yt_slow.status, 'error');
});

test('partial batch success handles cached, failed and queued videos separately', async () => {
  const calls = {};
  const f = fixture({
    prediction: async id => { calls[id] = (calls[id] || 0) + 1; return calls[id] === 1 ? { status: 'pending' } : safe; },
    batch: async () => ({ existing_predictions: [{ ...safe, video_id: 'https://www.youtube.com/watch?v=cached' }], failed_videos: [{ video_id: 'yt_failed', status: 'error', message: 'Unavailable' }], queued_videos: ['yt_new'] }),
  });
  await classifyVideos([video('cached'), video('failed'), video('new')], f.session);
  assert.equal(f.state.predictions.yt_cached.status, 'completed');
  assert.equal(f.state.predictions.yt_failed.status, 'error');
  assert.equal(f.state.predictions.yt_new.status, 'completed');
  assert.equal(calls.yt_failed, 1);
});

test('retrying a video not in the database really enqueues ingestion', async () => {
  let submitted = false;
  const f = fixture({ prediction: async () => submitted ? safe : { status: 'pending' }, batch: async videos => { submitted = true; return { queued_videos: videos.map(v => v.id) }; } });
  await classifyVideos([video('new')], f.session);
  assert.equal(submitted, true); assert.equal(f.state.predictions.yt_new.status, 'completed');
});

test('late response from a cancelled search cannot repopulate the list', async () => {
  const gate = deferred(); let requested = false;
  const f = fixture({ searchResult: async () => { requested = true; return gate.promise; } });
  const running = searchVideos('old keyword', 'all', f.session);
  await until(() => requested); f.controller.abort();
  gate.resolve({ status: 'completed', videos: [video('old')] }); await running;
  assert.equal(f.state.videos.length, 0); assert.equal(f.state.errors.length, 0);
});

test('missing URLs do not silently drop cards or attempt invalid downloads', async () => {
  const normalized = normalizeSearchVideos([{ id: 'broken', title: 'Still visible' }]);
  assert.equal(normalized.length, 1);
  const f = fixture({ batch: async () => assert.fail('must not enqueue a missing URL') });
  await classifyVideos(normalized, f.session);
  assert.equal(f.state.predictions.broken.status, 'error');
});

test('normalization recovers URL metadata and removes duplicate search items', () => {
  const url = 'https://www.youtube.com/watch?v=abcdefghijk';
  const normalized = normalizeSearchVideos([{ id: 'yt_abcdefghijk', title: 'A', url }, { id: 'yt_abcdefghijk', title: 'A duplicate', videoUrl: url }]);
  assert.equal(normalized.length, 1); assert.equal(normalized[0].videoUrl, url);
});

test('unclaimed batch IDs end with a retryable error rather than endless polling', async () => {
  const f = fixture(); await classifyVideos([video('omitted')], f.session);
  assert.equal(f.state.predictions.yt_omitted.status, 'error');
});

test('transient search polling error recovers without losing found videos', async () => {
  let calls = 0;
  const f = fixture({ searchResult: async () => { if (++calls === 1) throw new Error('transient'); return { status: 'completed', videos: [video('a')] }; }, prediction: async () => safe });
  await searchVideos('science', 'regular', f.session);
  assert.equal(f.state.videos.length, 1); assert.equal(f.state.errors.length, 0);
});
