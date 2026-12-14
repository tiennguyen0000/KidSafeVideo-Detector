import { useCallback, useMemo, useState } from 'react';
import { useVideoCheck } from '../state/VideoCheckProvider.jsx';
import SearchBox from '../components/SearchBox.jsx';
import TopicChips from '../components/TopicChips.jsx';
import KidVideoCard from '../components/KidVideoCard.jsx';
import PlayerModal from '../components/PlayerModal.jsx';
import Mascot from '../components/Mascot.jsx';
import RecommendedSection from '../components/RecommendedSection.jsx';

function useSearchSummary(ids, results) {
    return useMemo(() => {
        const counts = { safe: 0, checking: 0, blocked: 0, failed: 0 };
        for (const id of ids) counts[results[id]?.status || 'checking'] += 1;
        return counts;
    }, [ids, results]);
}

function HowItWorks() {
    const steps = [
        { emoji: '🔍', title: 'Bé tìm video', text: 'Gõ điều bé thích hoặc chọn một chủ đề.' },
        { emoji: '🛡️', title: 'Bạn Khiên kiểm tra', text: 'Hình ảnh, lời nói và âm thanh của từng video đều được xem xét.' },
        { emoji: '🎉', title: 'Bé xem video an toàn', text: 'Chỉ video an toàn mới mở được. Video không phù hợp sẽ được ẩn đi.' },
    ];
    return (
        <section className="how" aria-labelledby="how-title">
            <h2 id="how-title" className="section-title">Cách VGuard4Kids giúp bé</h2>
            <ol className="how__list">
                {steps.map((s, i) => (
                    <li key={s.title} className="how__step">
                        <span className="how__num" aria-hidden="true">{i + 1}</span>
                        <span className="how__emoji" aria-hidden="true">{s.emoji}</span>
                        <h3>{s.title}</h3>
                        <p>{s.text}</p>
                    </li>
                ))}
            </ol>
        </section>
    );
}

function LoadMore({ search, onLoadMore }) {
    if (search.more === 'end') {
        return (
            <p className="more more--end">
                <span aria-hidden="true">🌟</span> Bé đã xem hết video của chủ đề này rồi! Thử một chủ đề khác nhé.
            </p>
        );
    }
    const loading = search.more === 'loading';
    return (
        <div className="more">
            {search.more === 'error' && (
                <p className="form-error" role="alert">
                    {search.moreError}
                </p>
            )}
            {search.more === 'idle' && search.lastAdded === 0 && (
                <p className="hint">Trang vừa rồi chỉ có video bé đã thấy. Bấm tiếp để tìm thêm nhé.</p>
            )}
            <button type="button" className="btn btn--more" onClick={onLoadMore} disabled={loading} aria-busy={loading}>
                {loading ? (
                    <>
                        <span className="spinner spinner--light" aria-hidden="true" /> Bạn Khiên đang tìm thêm…
                    </>
                ) : (
                    <>
                        <span aria-hidden="true">🔄</span> {search.more === 'error' ? 'Thử lại' : 'Xem thêm video'}
                    </>
                )}
            </button>
        </div>
    );
}

export default function HomePage() {
    const { search: searchState, videos, results, history, settings, runSearch: search, loadMore, retry } = useVideoCheck();
    const [playing, setPlaying] = useState(null);
    const counts = useSearchSummary(searchState.ids, results);
    const busy = searchState.phase === 'searching';
    const closePlayer = useCallback(() => setPlaying(null), []);

    const visibleIds = searchState.ids.filter((id) => results[id]?.status !== 'blocked');
    const total = searchState.ids.length;
    const finished = total - counts.checking;

    return (
        <main id="main" className="container">
            <section className="hero">
                <Mascot mood={busy ? 'wait' : 'happy'} size={112} className="hero__mascot" />
                <h1 className="hero__title">Hôm nay bé muốn xem gì nào?</h1>
                <SearchBox initialValue={searchState.keyword} busy={busy} onSearch={search} />
                <TopicChips onPick={search} disabled={busy} />
                {history.length > 0 && (
                    <div className="recent">
                        <span className="recent__label">Bé đã tìm:</span>
                        {history.slice(0, 5).map((k) => (
                            <button key={k} type="button" className="recent__item" onClick={() => search(k)} disabled={busy}>
                                {k}
                            </button>
                        ))}
                    </div>
                )}
            </section>

            {searchState.phase === 'idle' && <HowItWorks />}

            {searchState.phase === 'searching' && (
                <section className="empty" aria-live="polite">
                    <Mascot mood="wait" size={96} className="bounce" />
                    <h2>Bạn Khiên đang tìm video cho bé…</h2>
                    <p>Chỉ mất vài giây thôi!</p>
                </section>
            )}

            {searchState.phase === 'error' && (
                <section className="empty" role="alert">
                    <Mascot mood="oops" size={96} />
                    <h2>Ối, chưa tìm được video</h2>
                    <p>{searchState.error}</p>
                    <button type="button" className="btn btn--primary" onClick={() => search(searchState.keyword)}>
                        Thử lại
                    </button>
                </section>
            )}

            {searchState.phase === 'done' && (
                <section aria-labelledby="results-title" className="results">
                    <div className="results__head">
                        <h2 id="results-title" className="section-title">
                            Kết quả cho “{searchState.keyword}”
                        </h2>
                        {total > 0 && (
                            <div className="progress" aria-label={`Đã kiểm tra ${finished} trên ${total} video`}>
                                <div className="progress__bar" style={{ width: `${Math.round((finished / total) * 100)}%` }} />
                            </div>
                        )}
                    </div>

                    {total > 0 && (
                        <p className="summary" aria-live="polite">
                            <span className="summary__item summary__item--safe">✅ {counts.safe} video an toàn</span>
                            {counts.checking > 0 && <span className="summary__item">⏳ {counts.checking} video đang kiểm tra</span>}
                            {counts.blocked > 0 && <span className="summary__item">🙈 {counts.blocked} video đã được ẩn</span>}
                        </p>
                    )}

                    {total === 0 && (
                        <div className="empty">
                            <Mascot mood="oops" size={88} />
                            <h3>Không tìm thấy video nào</h3>
                            <p>Bé thử từ khóa khác hoặc chọn một chủ đề ở trên nhé.</p>
                        </div>
                    )}

                    {total > 0 && counts.checking === 0 && counts.safe === 0 && (
                        <div className="empty">
                            <Mascot mood="oops" size={88} />
                            <h3>Chưa có video an toàn cho từ khóa này</h3>
                            <p>Bé thử một chủ đề khác nhé!</p>
                        </div>
                    )}

                    <ul className="grid">
                        {visibleIds.map((id) => (
                            <KidVideoCard key={id} video={videos[id]} result={results[id]} onOpen={setPlaying} onRetry={retry} />
                        ))}
                    </ul>

                    {counts.checking > 0 && (
                        <p className="hint center">Video mới tìm thấy cần được tải về và kiểm tra, có thể mất vài phút.</p>
                    )}

                    {total > 0 && <LoadMore search={searchState} onLoadMore={loadMore} />}
                </section>
            )}

            <RecommendedSection
                mode={settings.mode}
                excludeIds={searchState.ids}
                refreshKey={`${searchState.token}:${counts.safe}`}
                onOpen={setPlaying}
            />

            {playing && <PlayerModal video={playing} onClose={closePlayer} />}
        </main>
    );
}
