import { useCallback, useEffect, useState } from 'react';
import { getRecommendations } from '../api/client.js';
import { decodeTitle } from '../lib/videos.js';

const PAGE = 12;

/**
 * "Video gợi ý cho bé": videos the system already classified Safe with high confidence.
 * Every video here passed the model, so the child can open it directly.
 */
export default function RecommendedSection({ mode, excludeIds, refreshKey, onOpen }) {
    const [videos, setVideos] = useState([]);
    const [limit, setLimit] = useState(PAGE);
    const [status, setStatus] = useState('loading'); // loading | ready | error

    const load = useCallback(async (signal) => {
        try {
            // Ask for a few extra so hiding videos already in the current results keeps the row full.
            const data = await getRecommendations(mode, { limit: Math.min(limit + 12, 60), signal });
            setVideos(data?.videos || []);
            setStatus('ready');
        } catch (error) {
            if (error?.message !== 'cancelled') setStatus('error');
        }
    }, [mode, limit]);

    useEffect(() => {
        const controller = new AbortController();
        load(controller.signal);
        return () => controller.abort();
    }, [load, refreshKey]);

    const exclude = new Set(excludeIds);
    const visible = videos.filter((v) => !exclude.has(v.id));
    const shown = visible.slice(0, limit);

    if (status === 'loading' && videos.length === 0) {
        return (
            <section className="recommended" aria-busy="true" aria-labelledby="rec-title">
                <h2 id="rec-title" className="section-title">⭐ Video gợi ý cho bé</h2>
                <ul className="grid">
                    {Array.from({ length: 4 }, (_, i) => (
                        <li key={i} className="vcard vcard--skeleton">
                            <div className="vcard__thumb" />
                            <div className="vcard__body">
                                <div className="skeleton-line" />
                                <div className="skeleton-line skeleton-line--short" />
                            </div>
                        </li>
                    ))}
                </ul>
            </section>
        );
    }

    if (status === 'error' || shown.length === 0) return null; // nothing to recommend yet: keep the page clean

    return (
        <section className="recommended" aria-labelledby="rec-title">
            <div className="recommended__head">
                <h2 id="rec-title" className="section-title">⭐ Video gợi ý cho bé</h2>
                <p className="hint">Những video đã được Bạn Khiên kiểm tra là an toàn.</p>
            </div>
            <ul className="grid">
                {shown.map((video) => {
                    const title = decodeTitle(video.title) || 'Video an toàn';
                    return (
                        <li key={video.id} className="vcard vcard--safe">
                            <button
                                type="button"
                                className="vcard__button"
                                onClick={() => onOpen(video)}
                                aria-label={`Xem video: ${title}`}
                            >
                                <div className="vcard__thumb">
                                    <img src={video.thumbnail} alt="" loading="lazy" referrerPolicy="no-referrer" />
                                    <span className="badge badge--safe">✓ An toàn</span>
                                    <span className="vcard__play" aria-hidden="true">▶</span>
                                </div>
                                <div className="vcard__body">
                                    <h3 className="vcard__title">{title}</h3>
                                </div>
                            </button>
                        </li>
                    );
                })}
            </ul>
            {visible.length > limit && (
                <div className="more">
                    <button type="button" className="btn btn--ghost" onClick={() => setLimit((n) => n + PAGE)}>
                        Xem thêm video gợi ý
                    </button>
                </div>
            )}
        </section>
    );
}
