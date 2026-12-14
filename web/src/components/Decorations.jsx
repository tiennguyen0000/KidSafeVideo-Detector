/**
 * Decorative stars, sparkles and shooting stars in the empty side margins.
 * Purely visual: fixed behind the content, aria-hidden, no pointer events.
 */

function Star({ color }) {
    return (
        <svg viewBox="0 0 24 24" width="100%" height="100%">
            <path
                d="M12 2.5l2.9 6 6.6.8-4.9 4.5 1.3 6.5L12 17l-5.9 3.3 1.3-6.5L2.5 9.3l6.6-.8L12 2.5Z"
                fill={color}
                stroke="#2b3a67"
                strokeWidth="1.3"
                strokeLinejoin="round"
            />
        </svg>
    );
}

function Sparkle({ color }) {
    return (
        <svg viewBox="0 0 24 24" width="100%" height="100%">
            <path d="M12 1c.9 6 4.1 9.6 11 11-6.9 1.4-10.1 5-11 11-.9-6-4.1-9.6-11-11 6.9-1.4 10.1-5 11-11Z" fill={color} />
        </svg>
    );
}

function ShootingStar({ color, flip }) {
    return (
        <svg viewBox="0 0 64 32" width="100%" height="100%" style={flip ? { transform: 'scaleX(-1)' } : undefined}>
            <path d="M2 26c14-3 26-8 36-14" stroke={color} strokeWidth="5" strokeLinecap="round" opacity=".35" fill="none" />
            <path d="M8 29c12-2 22-6 31-11" stroke={color} strokeWidth="3" strokeLinecap="round" opacity=".6" fill="none" />
            <path
                d="M46 3.5l2.4 5 5.5.7-4.1 3.8 1.1 5.4-4.9-2.7-4.9 2.7 1.1-5.4-4.1-3.8 5.5-.7 2.4-5Z"
                fill={color}
                stroke="#2b3a67"
                strokeWidth="1.2"
                strokeLinejoin="round"
            />
        </svg>
    );
}

// Positions are in % of each side column (top) and px from the outer edge (x).
const LEFT = [
    { kind: 'sparkle', top: 12, x: 70, size: 16, color: '#c58af9', delay: 0 },
    { kind: 'star', top: 24, x: 28, size: 22, color: '#ffd94d', delay: 1.2 },
    { kind: 'shooting', top: 38, x: 34, size: 58, color: '#9b7bf0', delay: 0.4 },
    { kind: 'sparkle', top: 52, x: 84, size: 12, color: '#ff8fab', delay: 2.1 },
    { kind: 'star', top: 63, x: 54, size: 16, color: '#7fd6a4', delay: 0.8 },
    { kind: 'sparkle', top: 76, x: 22, size: 18, color: '#ffb3c7', delay: 1.6 },
    { kind: 'star', top: 88, x: 74, size: 20, color: '#ffb84d', delay: 2.6 },
];

const RIGHT = [
    { kind: 'star', top: 10, x: 40, size: 18, color: '#7fd6a4', delay: 0.6 },
    { kind: 'sparkle', top: 22, x: 86, size: 14, color: '#ffd94d', delay: 1.9 },
    { kind: 'shooting', top: 34, x: 30, size: 58, color: '#2bb3a8', delay: 1.1, flip: true },
    { kind: 'sparkle', top: 48, x: 66, size: 18, color: '#ff8fab', delay: 0.2 },
    { kind: 'star', top: 60, x: 24, size: 22, color: '#ffd94d', delay: 2.3 },
    { kind: 'sparkle', top: 72, x: 80, size: 12, color: '#9b7bf0', delay: 1.4 },
    { kind: 'star', top: 84, x: 48, size: 16, color: '#ff8fab', delay: 0.9 },
];

function Item({ item, side }) {
    const style = {
        top: `${item.top}%`,
        [side]: `${item.x}px`,
        width: `${item.size}px`,
        height: `${item.kind === 'shooting' ? item.size / 2 : item.size}px`,
        animationDelay: `${item.delay}s`,
    };
    return (
        <span className={`deco__item deco__item--${item.kind}`} style={style}>
            {item.kind === 'star' && <Star color={item.color} />}
            {item.kind === 'sparkle' && <Sparkle color={item.color} />}
            {item.kind === 'shooting' && <ShootingStar color={item.color} flip={item.flip} />}
        </span>
    );
}

export default function Decorations() {
    return (
        <div className="deco" aria-hidden="true">
            <div className="deco__side deco__side--left">
                {LEFT.map((item, i) => (
                    <Item key={i} item={item} side="left" />
                ))}
            </div>
            <div className="deco__side deco__side--right">
                {RIGHT.map((item, i) => (
                    <Item key={i} item={item} side="right" />
                ))}
            </div>
        </div>
    );
}
