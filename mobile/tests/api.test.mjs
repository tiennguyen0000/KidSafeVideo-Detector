import assert from 'node:assert/strict';
import { test, afterEach } from 'node:test';
import { createApi, delay } from '../src/lib/api.ts';
import { embedUrl, isShort, normalizeBaseUrl, playableUrl, videoId } from '../src/lib/domain.ts';

const originalFetch = globalThis.fetch;
afterEach(() => { globalThis.fetch = originalFetch; });

test('prediction encodes URL IDs and includes the selected encoder mode', async () => {
  let sent;
  globalThis.fetch = async (url, init) => { sent = { url, init }; return Response.json({ status: 'completed', prediction: 'Safe' }); };
  const result = await createApi('http://localhost:8001').prediction('https://youtube.com/watch?v=abc&x=2', 'balanced');
  assert.equal(sent.url, 'http://localhost:8001/api/inference/https%3A%2F%2Fyoutube.com%2Fwatch%3Fv%3Dabc%26x%3D2?mode=balanced');
  assert.equal(result.prediction, 'Safe');
});

test('training preserves multipart boundaries and the backend form contract', async () => {
  let sent;
  globalThis.fetch = async (url, init) => { sent = { url, init }; return Response.json({ job_id: 'job-1', status: 'triggered' }); };
  await createApi('http://localhost:8001').train('balanced', 25, 'gated', true);
  assert.equal(sent.init.method, 'POST');
  assert.ok(sent.init.body instanceof FormData);
  assert.equal(sent.init.headers['Content-Type'], undefined);
  assert.deepEqual(Object.fromEntries(sent.init.body), { mode: 'balanced', epochs: '25', fusion_type: 'gated', skip_precompute_if_cached: 'true' });
});

test('backend validation errors stay readable', async () => {
  globalThis.fetch = async () => Response.json({ detail: 'Training data is not ready' }, { status: 409 });
  await assert.rejects(createApi('http://localhost:8001').train('ultra_light', 20, 'gated', true), /Training data is not ready/);
});

test('non-JSON server failures have an HTTP error', async () => {
  globalThis.fetch = async () => new Response('Bad gateway', { status: 502 });
  await assert.rejects(createApi('http://localhost:8001').health(), /HTTP 502/);
});

test('batch sends full metadata and the mode without changing video IDs', async () => {
  let sent;
  globalThis.fetch = async (_url, init) => { sent = JSON.parse(init.body); return Response.json({ queued_videos: ['yt_abc'] }); };
  const videos = [{ id: 'yt_abc', title: 'Khoa học', videoUrl: 'https://youtube.com/watch?v=abc' }];
  await createApi('http://localhost:8001').batch(videos, 'ultra_light');
  assert.deepEqual(sent, { videos, mode: 'ultra_light' });
});

test('a successful response with malformed JSON is rejected', async () => {
  globalThis.fetch = async () => new Response('<html>Unexpected proxy response</html>');
  await assert.rejects(createApi('http://localhost:8001').health(), /dữ liệu không hợp lệ/);
});

test('aborted requests remain aborted rather than being reported as a timeout', async () => {
  const controller = new AbortController(); controller.abort();
  globalThis.fetch = async (_url, init) => { assert.equal(init.signal.aborted, true); throw new DOMException('Aborted', 'AbortError'); };
  await assert.rejects(createApi('http://localhost:8001').health(controller.signal), { name: 'AbortError' });
});

test('polling delays cancel immediately', async () => {
  const controller = new AbortController(); const pending = delay(60000, controller.signal); controller.abort();
  await assert.rejects(pending, /Đã hủy/);
});

test('API URL normalization accepts LAN and rejects unsafe or ambiguous values', () => {
  assert.equal(normalizeBaseUrl(' http://192.168.1.5:8001/ '), 'http://192.168.1.5:8001');
  for (const input of ['javascript:alert(1)', 'ftp://example.com', 'https://user:secret@example.com', 'https://example.com?key=secret', 'not a URL']) assert.throws(() => normalizeBaseUrl(input));
});

test('video identity and type match backend search metadata', () => {
  assert.equal(videoId({ id: 'yt_test', video_id: 'test' }), 'yt_test');
  assert.equal(isShort({ platform: 'youtube-shorts' }), true);
  assert.equal(isShort({ videoUrl: 'https://www.tiktok.com/@user/video/123' }), true);
  assert.equal(isShort({ duration: 0 }), false);
});

test('players allow only supported HTTPS sources and produce validated embeds', () => {
  const video = { id: 'yt_abcdefghijk', title: 'Video', videoUrl: 'https://www.youtube.com/watch?v=abcdefghijk' };
  assert.equal(embedUrl(video), 'https://www.youtube.com/embed/abcdefghijk');
  assert.equal(embedUrl({ title: 'Video', videoUrl: 'https://www.tiktok.com/@abc/video/1234' }), 'https://www.tiktok.com/player/v1/1234');
  for (const url of ['javascript:alert(1)', 'https://youtube.com.evil.com/watch?v=x', 'http://youtube.com/watch?v=x']) assert.equal(playableUrl({ title: 'Invalid', videoUrl: url }), null);
});
