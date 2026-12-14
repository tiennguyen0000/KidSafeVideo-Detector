import { decodeTitle } from '../lib/videos.js';

/**
 * Card shown to the child. Thumbnail and title are revealed only after the video
 * is classified Safe, because an unchecked thumbnail or title may itself be unsuitable.
 * Blocked videos are never passed to this component.
 */
export default function KidVideoCard({ video, result, onOpen, onRetry }) {
    const status = result?.status || 'checking';

    if (status === 'safe') {
        const title = decodeTitle(video.title) || 'Video an toàn';
        return (
            <li className="vcard vcard--safe">
                <button type="button" className="vcard__button" onClick={() => onOpen(video)} aria-label={`Xem video: ${title}`}>
                    <div className="vcard__thumb">
                        <img src={video.thumbnail} alt="" loading="lazy" referrerPolicy="no-referrer" />
                        <span className="badge badge--safe">✓ An toàn</span>
                        <span className="vcard__play" aria-hidden="true">▶</span>
                    </div>
                    <div className="vcard__body">
                        <h3 className="vcard__title">{title}</h3>
                        {video.channel && <p className="vcard__meta">{decodeTitle(video.channel)}</p>}
                    </div>
                </button>
            </li>
        );
    }

    if (status === 'failed') {
        return (
            <li className="vcard vcard--muted">
                <div className="vcard__thumb vcard__thumb--placeholder">
                    <span className="vcard__emoji" aria-hidden="true">🤔</span>
                </div>
                <div className="vcard__body">
                    <h3 className="vcard__title">Chưa kiểm tra được video này</h3>
                    <button type="button" className="link-button" onClick={() => onRetry(video.id)}>
                        Thử lại
                    </button>
                </div>
            </li>
        );
    }

    return (
        <li className="vcard vcard--checking" aria-busy="true">
            <div className="vcard__thumb vcard__thumb--placeholder">
                <span className="spinner" aria-hidden="true" />
            </div>
            <div className="vcard__body">
                <h3 className="vcard__title">Đang kiểm tra video…</h3>
                <p className="vcard__meta">Bé chờ một chút nhé!</p>
            </div>
        </li>
    );
}
