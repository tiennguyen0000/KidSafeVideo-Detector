import { useEffect, useRef } from 'react';
import { decodeTitle, embedUrl } from '../lib/videos.js';

export default function PlayerModal({ video, onClose }) {
    const closeRef = useRef(null);

    useEffect(() => {
        const previous = document.activeElement;
        closeRef.current?.focus();
        const onKey = (e) => e.key === 'Escape' && onClose();
        document.addEventListener('keydown', onKey);
        document.body.classList.add('no-scroll');
        return () => {
            document.removeEventListener('keydown', onKey);
            document.body.classList.remove('no-scroll');
            previous?.focus?.();
        };
    }, [onClose]);

    const title = decodeTitle(video.title) || 'Video an toàn';
    return (
        <div className="modal" role="dialog" aria-modal="true" aria-label={title} onClick={onClose}>
            <div className="modal__panel modal__panel--player" onClick={(e) => e.stopPropagation()}>
                <div className="modal__head">
                    <h2 className="modal__title">{title}</h2>
                    <button ref={closeRef} type="button" className="icon-button" onClick={onClose} aria-label="Đóng video">
                        ✕
                    </button>
                </div>
                <div className="player">
                    <iframe
                        src={embedUrl(video)}
                        title={title}
                        allow="autoplay; encrypted-media; picture-in-picture"
                        allowFullScreen
                        referrerPolicy="strict-origin-when-cross-origin"
                    />
                </div>
            </div>
        </div>
    );
}
