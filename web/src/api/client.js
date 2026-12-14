/**
 * Thin client for the VGuard4Kids backend. All calls are same-origin (nginx proxies
 * /api and /health to FastAPI), so no API base URL or CORS setup is needed.
 */

const DEFAULT_TIMEOUT_MS = 20000;

export class ApiError extends Error {
    constructor(message, { status = 0, cause } = {}) {
        super(message);
        this.name = 'ApiError';
        this.status = status;
        this.cause = cause;
    }
}

async function request(path, { method = 'GET', body, timeoutMs = DEFAULT_TIMEOUT_MS, signal } = {}) {
    const controller = new AbortController();
    const timer = setTimeout(() => controller.abort(), timeoutMs);
    const onAbort = () => controller.abort();
    signal?.addEventListener('abort', onAbort);

    try {
        const response = await fetch(path, {
            method,
            headers: body ? { 'Content-Type': 'application/json' } : undefined,
            body: body ? JSON.stringify(body) : undefined,
            signal: controller.signal,
        });
        let data = null;
        try {
            data = await response.json();
        } catch {
            data = null;
        }
        if (!response.ok) {
            throw new ApiError(data?.detail || `HTTP ${response.status}`, { status: response.status });
        }
        return data;
    } catch (error) {
        if (error instanceof ApiError) throw error;
        if (error?.name === 'AbortError') {
            throw new ApiError(signal?.aborted ? 'cancelled' : 'timeout', { cause: error });
        }
        throw new ApiError('network', { cause: error });
    } finally {
        clearTimeout(timer);
        signal?.removeEventListener('abort', onAbort);
    }
}

export function getHealth() {
    return request('/health', { timeoutMs: 8000 });
}

/** Start a YouTube search (Airflow DAG). Returns { status, dag_run_id }. */
export function startSearch(keyword, { safeSearch = 'strict', maxResults = 24, pageTokens = null } = {}) {
    const body = { keyword, video_type: 'short', max_results: maxResults, safe_search: safeSearch };
    if (pageTokens) body.page_tokens = pageTokens; // "load more": next page of the same search
    return request('/api/search-videos', { method: 'POST', body });
}

/** Poll search results: { status: 'pending' | 'completed' | 'error', videos? }. */
export function getSearchResults(dagRunId, { signal } = {}) {
    return request(`/api/search-results/${encodeURIComponent(dagRunId)}`, { signal });
}

/**
 * Ask the backend to classify videos. Cached results come back immediately in
 * existing_predictions; the rest are listed in queued_videos and must be polled.
 */
export function classifyVideos(videos, mode, { fromKidSearch = false, keyword } = {}) {
    const body = { videos, mode };
    if (fromKidSearch) {
        // Found with YouTube safe search on: eligible for the "Video gợi ý" pool once classified Safe.
        body.origin = 'kid_web';
        body.keyword = keyword;
    }
    return request('/api/inference/batch', { method: 'POST', body, timeoutMs: 30000 });
}

/** Videos already classified Safe with high confidence (>= 90%), most confident first. */
export function getRecommendations(mode, { limit = 12, signal } = {}) {
    const query = new URLSearchParams({ mode, limit: String(limit) });
    return request(`/api/recommendations?${query}`, { signal });
}

/** Poll one video. `id` is the frontend id (yt_<id>); the route accepts it as a path. */
export function getVideoResult(id, mode, { signal } = {}) {
    const query = mode ? `?mode=${encodeURIComponent(mode)}` : '';
    return request(`/api/inference/${encodeURIComponent(id)}${query}`, { signal });
}
