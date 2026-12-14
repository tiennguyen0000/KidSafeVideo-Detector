export const TOPICS = [
    { emoji: '🐶', label: 'Động vật', keyword: 'con vật dễ thương cho bé', tone: 'pink' },
    { emoji: '🔬', label: 'Khoa học', keyword: 'khoa học vui cho bé', tone: 'blue' },
    { emoji: '🎵', label: 'Âm nhạc', keyword: 'nhạc thiếu nhi', tone: 'green' },
    { emoji: '🎨', label: 'Vẽ tranh', keyword: 'dạy bé vẽ tranh', tone: 'orange' },
    { emoji: '📚', label: 'Truyện cổ tích', keyword: 'truyện cổ tích việt nam', tone: 'purple' },
    { emoji: '🔤', label: 'Học tiếng Anh', keyword: 'học tiếng anh cho bé', tone: 'teal' },
];

export default function TopicChips({ onPick, disabled }) {
    return (
        <ul className="chips" aria-label="Chủ đề gợi ý">
            {TOPICS.map((t) => (
                <li key={t.label}>
                    <button
                        type="button"
                        className={`chip chip--${t.tone}`}
                        disabled={disabled}
                        onClick={() => onPick(t.keyword)}
                    >
                        <span aria-hidden="true">{t.emoji}</span> {t.label}
                    </button>
                </li>
            ))}
        </ul>
    );
}
