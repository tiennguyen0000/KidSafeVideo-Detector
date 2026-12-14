import { createContext, useCallback, useContext, useEffect, useMemo, useReducer, useRef } from 'react';
import { classifyVideos, getSearchResults, getVideoResult, startSearch } from '../api/client.js';
import { normalizeSearchVideo } from '../lib/videos.js';
import { loadSession, loadSettings, saveSession, saveSettings } from '../lib/settings.js';

/*
 * One store for search + classification, shared by the kid view and the parent corner.
 *
 * Result status per video:
 *   checking – sent to the backend, waiting for a prediction (polled)
 *   safe     – prediction === 'Safe'   (the only state a child can open)
 *   blocked  – any other prediction    (hidden from the child, listed for parents)
 *   failed   – error, timeout or not processable
 */

const SEARCH_POLL_MS = 2000;
const SEARCH_TIMEOUT_MS = 90 * 1000;
const RESULT_POLL_MS = 4000;
const RESULT_TIMEOUT_MS = 15 * 60 * 1000; // download + preprocessing + inference on CPU
const MAX_PARALLEL_POLLS = 6;
const SESSION_KEY = 'vg4k.session.v1';

const VideoCheckContext = createContext(null);

function initialState() {
    const settings = loadSettings();
    const session = loadSession(SESSION_KEY, null);
    const sameMode = session && session.mode === settings.mode;
    return {
        settings,
        videos: sameMode ? session.videos || {} : {},
        results: sameMode ? keepFinal(session.results || {}) : {},
        search: sameMode && session.search
            ? {
                ...idleSearch(),
                ...session.search,
                phase: session.search.ids?.length ? 'done' : 'idle',
                error: null,
                more: session.search.nextTokens ? 'idle' : session.search.ids?.length ? 'end' : 'idle',
            }
            : idleSearch(),
        history: sameMode ? session.history || [] : [],
        linkChecks: sameMode ? session.linkChecks || [] : [],
    };
}

function idleSearch() {
    // more: 'idle' (can load more) | 'loading' | 'error' | 'end' (no further pages)
    return { keyword: '', ids: [], phase: 'idle', error: null, token: 0, nextTokens: null, more: 'idle', moreError: null };
}

/** After a reload, checks still in progress keep being polled, with a fresh timeout. */
function keepFinal(results) {
    const out = {};
    for (const [id, r] of Object.entries(results)) {
        out[id] = r.status === 'checking' ? { ...r, startedAt: Date.now() } : r;
    }
    return out;
}

function toResult(apiResult) {
    if (apiResult?.status === 'completed' && apiResult.prediction) {
        return {
            status: apiResult.prediction === 'Safe' ? 'safe' : 'blocked',
            label: apiResult.prediction,
            confidence: typeof apiResult.confidence === 'number' ? apiResult.confidence : null,
            source: apiResult.source || 'inference_cache',
            probabilities: apiResult.probabilities?.fused || null,
            message: null,
        };
    }
    if (apiResult?.status === 'error') {
        const message = apiResult.reason === 'download_failed'
            ? 'Không tải được video này từ YouTube (video bị giới hạn hoặc YouTube chặn tải).'
            : 'Hệ thống không xử lý được video này.';
        return { status: 'failed', message };
    }
    return null; // still pending / processing
}

function reducer(state, action) {
    switch (action.type) {
        case 'settings': {
            const settings = { ...state.settings, ...action.settings };
            if (settings.mode !== state.settings.mode) {
                // Predictions are per model mode: start fresh.
                return { ...state, settings, results: {}, search: idleSearch(), linkChecks: [] };
            }
            return { ...state, settings };
        }
        case 'search/start':
            return {
                ...state,
                search: { ...idleSearch(), keyword: action.keyword, phase: 'searching', token: action.token },
                history: [action.keyword, ...state.history.filter((k) => k !== action.keyword)].slice(0, 8),
            };
        case 'search/videos': {
            if (action.token !== state.search.token) return state;
            const videos = { ...state.videos };
            for (const v of action.videos) videos[v.id] = v;
            return {
                ...state,
                videos,
                search: {
                    ...state.search,
                    ids: action.videos.map((v) => v.id),
                    phase: 'done',
                    nextTokens: action.nextTokens,
                    more: action.nextTokens ? 'idle' : 'end',
                },
            };
        }
        case 'more/start':
            if (action.token !== state.search.token) return state;
            return { ...state, search: { ...state.search, more: 'loading', moreError: null } };
        case 'more/videos': {
            if (action.token !== state.search.token) return state;
            const videos = { ...state.videos };
            const known = new Set(state.search.ids);
            const added = [];
            for (const v of action.videos) {
                if (known.has(v.id)) continue;
                known.add(v.id);
                videos[v.id] = v;
                added.push(v.id);
            }
            return {
                ...state,
                videos,
                search: {
                    ...state.search,
                    ids: [...state.search.ids, ...added],
                    nextTokens: action.nextTokens,
                    more: action.nextTokens ? 'idle' : 'end',
                    lastAdded: added.length,
                },
            };
        }
        case 'more/error':
            if (action.token !== state.search.token) return state;
            return { ...state, search: { ...state.search, more: 'error', moreError: action.error } };
        case 'search/error':
            if (action.token !== state.search.token) return state;
            return { ...state, search: { ...state.search, phase: 'error', error: action.error } };
        case 'video/add': {
            const videos = { ...state.videos, [action.video.id]: { ...state.videos[action.video.id], ...action.video } };
            return { ...state, videos };
        }
        case 'link/add':
            return { ...state, linkChecks: [action.id, ...state.linkChecks.filter((id) => id !== action.id)].slice(0, 20) };
        case 'check/start': {
            const results = { ...state.results };
            const now = Date.now();
            for (const id of action.ids) results[id] = { status: 'checking', startedAt: now };
            return { ...state, results };
        }
        case 'check/update': {
            const results = { ...state.results };
            for (const [id, r] of Object.entries(action.updates)) {
                results[id] = { ...results[id], ...r, updatedAt: Date.now() };
            }
            return { ...state, results };
        }
        case 'session/clear':
            return { ...state, videos: {}, results: {}, search: idleSearch(), history: [], linkChecks: [] };
        default:
            return state;
    }
}

function friendlyError(error) {
    switch (error?.message) {
        case 'network':
            return 'Không kết nối được tới hệ thống. Hãy kiểm tra mạng rồi thử lại nhé.';
        case 'timeout':
            return 'Hệ thống đang bận, phản hồi chậm quá. Thử lại sau ít phút nhé.';
        default:
            return 'Có lỗi xảy ra, hãy thử lại nhé.';
    }
}

export function VideoCheckProvider({ children }) {
    const [state, dispatch] = useReducer(reducer, undefined, initialState);
    const stateRef = useRef(state);
    stateRef.current = state;
    const searchToken = useRef(state.search.token || 0);
    const pollBusy = useRef(false);

    // Persist the session (videos + final results) so a reload keeps what was already checked.
    useEffect(() => {
        saveSession(SESSION_KEY, {
            mode: state.settings.mode,
            videos: state.videos,
            results: state.results,
            search: {
                keyword: state.search.keyword,
                ids: state.search.ids,
                token: state.search.token,
                nextTokens: state.search.nextTokens,
            },
            history: state.history,
            linkChecks: state.linkChecks,
        });
    }, [state.settings.mode, state.videos, state.results, state.search, state.history, state.linkChecks]);

    useEffect(() => saveSettings(state.settings), [state.settings]);

    /** Send videos for classification; cached predictions come back immediately. */
    const checkVideos = useCallback(async (videos, origin = {}) => {
        const { results, settings } = stateRef.current;
        const todo = videos.filter((v) => {
            const r = results[v.id];
            return !r || r.status === 'failed';
        });
        if (todo.length === 0) return;
        dispatch({ type: 'check/start', ids: todo.map((v) => v.id) });
        try {
            const response = await classifyVideos(todo, settings.mode, origin);
            const updates = {};
            for (const p of response.existing_predictions || []) {
                const r = toResult(p);
                if (r) updates[p.video_id] = r;
            }
            const queued = new Set(response.queued_videos || []);
            for (const v of todo) {
                if (!updates[v.id] && !queued.has(v.id)) {
                    updates[v.id] = { status: 'failed', message: 'Video này không xử lý được.' };
                }
            }
            if (Object.keys(updates).length) dispatch({ type: 'check/update', updates });
        } catch (error) {
            const updates = {};
            for (const v of todo) updates[v.id] = { status: 'failed', message: friendlyError(error) };
            dispatch({ type: 'check/update', updates });
        }
    }, []);

    /** Start one search page (Airflow DAG) and wait for its results. Returns null if superseded. */
    const fetchSearchPage = useCallback(async (keyword, token, pageTokens = null) => {
        const started = await startSearch(keyword, { safeSearch: stateRef.current.settings.safeSearch, pageTokens });
        if (started?.status !== 'searching' || !started.dag_run_id) throw new Error('search');
        const deadline = Date.now() + SEARCH_TIMEOUT_MS;
        while (Date.now() < deadline) {
            await new Promise((r) => setTimeout(r, SEARCH_POLL_MS));
            if (token !== searchToken.current) return null; // a newer search replaced this one
            const result = await getSearchResults(started.dag_run_id);
            if (result?.status === 'completed') {
                const seen = new Set();
                const videos = (result.videos || [])
                    .map(normalizeSearchVideo)
                    .filter((v) => v.videoUrl && v.video_id && !seen.has(v.id) && seen.add(v.id));
                return { videos, nextTokens: result.has_more ? result.next_page_tokens : null };
            }
            if (result?.status === 'error') throw new Error('search');
        }
        throw new Error('timeout');
    }, []);

    const search = useCallback(async (rawKeyword) => {
        const keyword = rawKeyword.trim().slice(0, 120);
        if (!keyword) return;
        const token = ++searchToken.current;
        dispatch({ type: 'search/start', keyword, token });
        try {
            const page = await fetchSearchPage(keyword, token);
            if (!page) return;
            dispatch({ type: 'search/videos', token, videos: page.videos, nextTokens: page.nextTokens });
            if (page.videos.length) checkVideos(page.videos, { fromKidSearch: true, keyword });
        } catch (error) {
            if (token !== searchToken.current) return;
            dispatch({ type: 'search/error', token, error: friendlyError(error) });
        }
    }, [checkVideos, fetchSearchPage]);

    /** "Xem thêm": fetch the next page of the current search and append new videos. */
    const loadMore = useCallback(async () => {
        const { search: current } = stateRef.current;
        if (current.phase !== 'done' || current.more === 'loading' || !current.nextTokens) return;
        const token = current.token;
        dispatch({ type: 'more/start', token });
        try {
            const page = await fetchSearchPage(current.keyword, token, current.nextTokens);
            if (!page) return;
            const known = new Set(stateRef.current.search.ids);
            const fresh = page.videos.filter((v) => !known.has(v.id));
            dispatch({ type: 'more/videos', token, videos: page.videos, nextTokens: page.nextTokens });
            if (fresh.length) checkVideos(fresh, { fromKidSearch: true, keyword: current.keyword });
        } catch (error) {
            if (token !== searchToken.current) return;
            dispatch({ type: 'more/error', token, error: friendlyError(error) });
        }
    }, [checkVideos, fetchSearchPage]);

    const checkLink = useCallback((video) => {
        dispatch({ type: 'video/add', video });
        dispatch({ type: 'link/add', id: video.id });
        checkVideos([video]);
    }, [checkVideos]);

    const retry = useCallback((id) => {
        const video = stateRef.current.videos[id];
        if (video) checkVideos([video]);
    }, [checkVideos]);

    // Poll every video still being checked. Pauses while the tab is hidden.
    useEffect(() => {
        const tick = async () => {
            if (pollBusy.current || document.hidden) return;
            const { results, settings } = stateRef.current;
            const pending = Object.entries(results).filter(([, r]) => r.status === 'checking');
            if (!pending.length) return;
            pollBusy.current = true;
            try {
                const updates = {};
                const now = Date.now();
                const queue = [];
                for (const [id, r] of pending) {
                    if (now - (r.startedAt || now) > RESULT_TIMEOUT_MS) {
                        updates[id] = { status: 'failed', message: 'Kiểm tra quá lâu nên đã dừng lại.' };
                    } else {
                        queue.push(id);
                    }
                }
                for (let i = 0; i < queue.length; i += MAX_PARALLEL_POLLS) {
                    const chunk = queue.slice(i, i + MAX_PARALLEL_POLLS);
                    const answers = await Promise.allSettled(chunk.map((id) => getVideoResult(id, settings.mode)));
                    answers.forEach((answer, k) => {
                        if (answer.status !== 'fulfilled') return; // transient error: try again next tick
                        const r = toResult(answer.value);
                        if (r) updates[chunk[k]] = r;
                    });
                }
                if (Object.keys(updates).length) dispatch({ type: 'check/update', updates });
            } finally {
                pollBusy.current = false;
            }
        };
        const timer = setInterval(tick, RESULT_POLL_MS);
        document.addEventListener('visibilitychange', tick);
        return () => {
            clearInterval(timer);
            document.removeEventListener('visibilitychange', tick);
        };
    }, []);

    const value = useMemo(() => ({
        ...state,
        runSearch: search,
        loadMore,
        checkLink,
        retry,
        updateSettings: (settings) => dispatch({ type: 'settings', settings }),
        clearSession: () => dispatch({ type: 'session/clear' }),
    }), [state, search, loadMore, checkLink, retry]);

    return <VideoCheckContext.Provider value={value}>{children}</VideoCheckContext.Provider>;
}

export function useVideoCheck() {
    const ctx = useContext(VideoCheckContext);
    if (!ctx) throw new Error('useVideoCheck must be used inside VideoCheckProvider');
    return ctx;
}
