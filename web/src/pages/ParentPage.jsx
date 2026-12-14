import { useMemo, useState } from 'react';
import { useVideoCheck } from '../state/VideoCheckProvider.jsx';
import ParentGate from '../components/ParentGate.jsx';
import { decodeTitle, labelInfo, parseYouTubeId, videoFromYouTubeId } from '../lib/videos.js';
import { isParentUnlocked, lockParent } from '../lib/settings.js';

const SOURCE_TEXT = {
    feature_store: 'Nhãn từ dữ liệu huấn luyện',
    inference_cache: 'Mô hình dự đoán',
};

function ResultBadge({ result }) {
    if (!result || result.status === 'checking') {
        return <span className="badge badge--wait">⏳ Đang kiểm tra</span>;
    }
    if (result.status === 'failed') {
        return <span className="badge badge--fail">✖ Không kiểm tra được</span>;
    }
    const info = labelInfo(result.label);
    return (
        <span className={`badge badge--${info.tone}`}>
            {info.emoji} {info.text}
        </span>
    );
}

function ResultRow({ video, result, onRetry }) {
    const title = decodeTitle(video?.title) || video?.videoUrl || 'Video';
    const confidence = typeof result?.confidence === 'number' ? Math.round(result.confidence * 100) : null;
    return (
        <li className="row">
            <div className="row__thumb">
                {video?.thumbnail ? <img src={video.thumbnail} alt="" loading="lazy" referrerPolicy="no-referrer" /> : null}
            </div>
            <div className="row__body">
                <p className="row__title">{title}</p>
                <p className="row__meta">
                    <a href={video?.videoUrl} target="_blank" rel="noopener noreferrer">
                        Mở trên YouTube ↗
                    </a>
                </p>
            </div>
            <div className="row__result">
                <ResultBadge result={result} />
                {result?.status === 'safe' || result?.status === 'blocked' ? (
                    <span className="row__meta">
                        {confidence !== null && `Độ tin cậy ${confidence}% · `}
                        {SOURCE_TEXT[result.source] || 'Mô hình dự đoán'}
                    </span>
                ) : null}
                {result?.status === 'failed' && (
                    <>
                        {result.message && <span className="row__meta">{result.message}</span>}
                        <button type="button" className="link-button" onClick={() => onRetry(video.id)}>
                            Thử lại
                        </button>
                    </>
                )}
            </div>
        </li>
    );
}

function LinkChecker() {
    const { checkLink, linkChecks, videos, results, retry } = useVideoCheck();
    const [value, setValue] = useState('');
    const [error, setError] = useState('');

    const submit = (e) => {
        e.preventDefault();
        const ytId = parseYouTubeId(value);
        if (!ytId) {
            setError('Đường link chưa đúng. Hãy dán link YouTube, ví dụ https://www.youtube.com/watch?v=… hoặc link Shorts.');
            return;
        }
        setError('');
        setValue('');
        checkLink(videoFromYouTubeId(ytId));
    };

    return (
        <section className="panel" aria-labelledby="link-title">
            <h2 id="link-title" className="panel__title">Kiểm tra một video</h2>
            <p>Dán đường link YouTube (video thường hoặc Shorts) để xem video có phù hợp với bé không.</p>
            <form className="field-row" onSubmit={submit}>
                <label htmlFor="link-input" className="sr-only">
                    Link YouTube
                </label>
                <input
                    id="link-input"
                    className="input"
                    type="url"
                    inputMode="url"
                    placeholder="https://www.youtube.com/watch?v=…"
                    value={value}
                    onChange={(e) => setValue(e.target.value)}
                    aria-describedby={error ? 'link-error' : 'link-hint'}
                />
                <button className="btn btn--primary" type="submit" disabled={!value.trim()}>
                    Kiểm tra
                </button>
            </form>
            {error ? (
                <p id="link-error" className="form-error" role="alert">
                    {error}
                </p>
            ) : (
                <p id="link-hint" className="hint">
                    Video chưa có trong hệ thống sẽ được tải về và phân tích, thường mất vài phút.
                </p>
            )}
            {linkChecks.length > 0 && (
                <ul className="rows" aria-live="polite">
                    {linkChecks.map((id) => (
                        <ResultRow key={id} video={videos[id]} result={results[id]} onRetry={retry} />
                    ))}
                </ul>
            )}
        </section>
    );
}

function SearchReport() {
    const { search, videos, results, retry } = useVideoCheck();
    const [showAll, setShowAll] = useState(false);
    const rows = useMemo(() => {
        const ids = search.ids.filter((id) => showAll || results[id]?.status !== 'safe');
        const order = { blocked: 0, failed: 1, checking: 2, safe: 3 };
        return ids.sort((a, b) => (order[results[a]?.status] ?? 2) - (order[results[b]?.status] ?? 2));
    }, [search.ids, results, showAll]);
    const blocked = search.ids.filter((id) => results[id]?.status === 'blocked').length;

    return (
        <section className="panel" aria-labelledby="report-title">
            <h2 id="report-title" className="panel__title">Kết quả lần tìm kiếm gần nhất</h2>
            {search.ids.length === 0 ? (
                <p>Chưa có lần tìm kiếm nào trong phiên này.</p>
            ) : (
                <>
                    <p>
                        Từ khóa <strong>“{search.keyword}”</strong>: {search.ids.length} video, trong đó{' '}
                        <strong>{blocked}</strong> video đã được ẩn khỏi bé.
                    </p>
                    <label className="toggle">
                        <input type="checkbox" checked={showAll} onChange={(e) => setShowAll(e.target.checked)} />
                        Hiện cả video an toàn
                    </label>
                    {rows.length === 0 ? (
                        <p className="hint">Không có video nào bị ẩn.</p>
                    ) : (
                        <ul className="rows">
                            {rows.map((id) => (
                                <ResultRow key={id} video={videos[id]} result={results[id]} onRetry={retry} />
                            ))}
                        </ul>
                    )}
                </>
            )}
        </section>
    );
}

function Settings() {
    const { settings, updateSettings, clearSession } = useVideoCheck();
    return (
        <section className="panel" aria-labelledby="settings-title">
            <h2 id="settings-title" className="panel__title">Cài đặt</h2>
            <fieldset className="options">
                <legend>Chế độ mô hình</legend>
                <label className="option">
                    <input
                        type="radio"
                        name="mode"
                        checked={settings.mode === 'ultra_light'}
                        onChange={() => updateSettings({ mode: 'ultra_light' })}
                    />
                    <span>
                        <strong>Ultra-Light (khuyên dùng)</strong>
                        <br />
                        Nhanh, chính xác nhất, dùng hình ảnh, lời nói và âm thanh.
                    </span>
                </label>
                <label className="option">
                    <input
                        type="radio"
                        name="mode"
                        checked={settings.mode === 'balanced'}
                        onChange={() => updateSettings({ mode: 'balanced' })}
                    />
                    <span>
                        <strong>Balanced</strong>
                        <br />
                        Dùng mô hình ngôn ngữ tiếng Việt lớn hơn, chậm hơn.
                    </span>
                </label>
            </fieldset>
            <fieldset className="options">
                <legend>Tìm kiếm an toàn của YouTube</legend>
                <label className="option">
                    <input
                        type="radio"
                        name="safe"
                        checked={settings.safeSearch === 'strict'}
                        onChange={() => updateSettings({ safeSearch: 'strict' })}
                    />
                    <span>
                        <strong>Nghiêm ngặt (khuyên dùng)</strong>
                        <br />
                        YouTube lọc bớt nội dung người lớn trước khi VGuard4Kids kiểm tra.
                    </span>
                </label>
                <label className="option">
                    <input
                        type="radio"
                        name="safe"
                        checked={settings.safeSearch === 'moderate'}
                        onChange={() => updateSettings({ safeSearch: 'moderate' })}
                    />
                    <span>
                        <strong>Vừa phải</strong>
                        <br />
                        Nhiều kết quả hơn; VGuard4Kids vẫn kiểm tra từng video.
                    </span>
                </label>
            </fieldset>
            <button type="button" className="btn btn--ghost" onClick={clearSession}>
                Xóa lịch sử phiên này
            </button>
        </section>
    );
}

export default function ParentPage() {
    const [unlocked, setUnlocked] = useState(isParentUnlocked);

    if (!unlocked) {
        return (
            <main id="main" className="container narrow">
                <ParentGate onUnlock={() => setUnlocked(true)} />
            </main>
        );
    }

    return (
        <main id="main" className="container narrow">
            <div className="parent-head">
                <h1 className="page-title">Góc phụ huynh</h1>
                <button
                    type="button"
                    className="btn btn--ghost btn--sm"
                    onClick={() => {
                        lockParent();
                        setUnlocked(false);
                    }}
                >
                    🔒 Khóa lại
                </button>
            </div>
            <LinkChecker />
            <SearchReport />
            <Settings />
            <section className="panel panel--note">
                <h2 className="panel__title">Về kết quả kiểm tra</h2>
                <p>
                    VGuard4Kids phân loại video thành bốn nhóm: An toàn, Bạo lực – kích động, Nội dung nhạy cảm và Mê tín – gây
                    sợ hãi, dựa trên hình ảnh, lời nói và âm thanh của video. Mô hình đúng khoảng 84% trên bộ dữ liệu kiểm thử,
                    nên vẫn có thể nhầm. Bố mẹ nên cùng xem với bé khi có thể.
                </p>
            </section>
        </main>
    );
}
