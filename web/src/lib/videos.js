/** Video helpers shared by the kid view and the parent corner. */

export const LABELS = {
    Safe: { text: 'An toàn', emoji: '✅', tone: 'safe' },
    Aggressive: { text: 'Bạo lực, kích động', emoji: '⚠️', tone: 'aggressive' },
    Sexual: { text: 'Nội dung nhạy cảm', emoji: '🔞', tone: 'sexual' },
    Superstition: { text: 'Mê tín, gây sợ hãi', emoji: '👻', tone: 'superstition' },
};

export function labelInfo(label) {
    return LABELS[label] || { text: 'Chưa rõ', emoji: '❔', tone: 'unknown' };
}

const YT_ID = /^[A-Za-z0-9_-]{11}$/;

/** Extract a YouTube video id from the common URL shapes (watch, youtu.be, shorts, embed, live). */
export function parseYouTubeId(input) {
    const raw = (input || '').trim();
    if (YT_ID.test(raw)) return raw;
    let url;
    try {
        url = new URL(raw.startsWith('http') ? raw : `https://${raw}`);
    } catch {
        return null;
    }
    const host = url.hostname.replace(/^www\.|^m\.|^music\./, '');
    if (host === 'youtu.be') {
        const id = url.pathname.slice(1).split('/')[0];
        return YT_ID.test(id) ? id : null;
    }
    if (host === 'youtube.com' || host === 'youtube-nocookie.com') {
        const v = url.searchParams.get('v');
        if (v && YT_ID.test(v)) return v;
        const match = url.pathname.match(/^\/(shorts|embed|live|v)\/([A-Za-z0-9_-]{11})/);
        if (match) return match[2];
    }
    return null;
}

/** The DB primary key for YouTube videos is the canonical watch URL. */
export function canonicalYouTubeUrl(ytId) {
    return `https://www.youtube.com/watch?v=${ytId}`;
}

/** Minimal video record sent to /api/inference/batch for a pasted link. */
export function videoFromYouTubeId(ytId) {
    return {
        id: `yt_${ytId}`,
        video_id: ytId,
        videoUrl: canonicalYouTubeUrl(ytId),
        title: '',
        thumbnail: `https://i.ytimg.com/vi/${ytId}/hqdefault.jpg`,
        platform: 'youtube',
        source: 'web',
    };
}

/** Keep only the fields the UI and the batch endpoint need from a search result. */
export function normalizeSearchVideo(video) {
    const ytId = video.video_id || (video.id?.startsWith('yt_') ? video.id.slice(3) : null);
    return {
        id: video.id || (ytId ? `yt_${ytId}` : video.videoUrl),
        video_id: ytId,
        videoUrl: video.videoUrl || (ytId ? canonicalYouTubeUrl(ytId) : ''),
        title: video.title || '',
        channel: video.channel_title || '',
        thumbnail: video.thumbnail || (ytId ? `https://i.ytimg.com/vi/${ytId}/hqdefault.jpg` : ''),
        platform: video.platform || 'youtube',
        source: video.source || 'youtube',
    };
}

export function embedUrl(video) {
    const params = new URLSearchParams({ autoplay: '1', rel: '0', modestbranding: '1', playsinline: '1' });
    return `https://www.youtube-nocookie.com/embed/${video.video_id}?${params}`;
}

/** Decode a few HTML entities the YouTube Data API leaves in titles (&amp; &#39; ...). */
export function decodeTitle(text) {
    if (!text) return '';
    const el = document.createElement('textarea');
    el.innerHTML = text;
    return el.value;
}
