/** "Bạn Khiên" – the shield mascot. mood: happy | wait | oops */
export default function Mascot({ mood = 'happy', size = 96, className = '' }) {
    const mouth = {
        happy: 'M38 70c7 7 17 7 24 0',
        wait: 'M40 71h20',
        oops: 'M40 74c6-6 14-6 20 0',
    }[mood];
    return (
        <svg
            className={`mascot mascot--${mood} ${className}`}
            width={size}
            height={size}
            viewBox="0 0 100 100"
            role="img"
            aria-hidden="true"
        >
            <path d="M50 6 14 20v24c0 23 15.3 40 36 46 20.7-6 36-23 36-46V20L50 6Z" fill="#4caf7d" />
            <path d="M50 14 22 25v19c0 18 11.7 31.6 28 36.6V14Z" fill="#5ec08d" />
            <circle cx="37" cy="47" r="8" fill="#fff" />
            <circle cx="63" cy="47" r="8" fill="#fff" />
            <circle className="mascot__pupil" cx="38.5" cy="48.5" r="3.6" fill="#2b3a67" />
            <circle className="mascot__pupil" cx="64.5" cy="48.5" r="3.6" fill="#2b3a67" />
            <circle cx="28" cy="60" r="4" fill="#ff9aa2" opacity=".7" />
            <circle cx="72" cy="60" r="4" fill="#ff9aa2" opacity=".7" />
            <path d={mouth} stroke="#fff" strokeWidth="5" fill="none" strokeLinecap="round" />
        </svg>
    );
}
