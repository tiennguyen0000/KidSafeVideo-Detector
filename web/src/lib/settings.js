/** Parent settings persisted in localStorage; session data in sessionStorage. */

const SETTINGS_KEY = 'vg4k.settings';
const GATE_KEY = 'vg4k.parentUnlockedUntil';
export const PARENT_UNLOCK_MINUTES = 15;

export const DEFAULT_SETTINGS = {
    mode: 'ultra_light', // 'ultra_light' | 'balanced'
    safeSearch: 'strict', // 'strict' | 'moderate'
};

function safeParse(text, fallback) {
    try {
        return text ? JSON.parse(text) : fallback;
    } catch {
        return fallback;
    }
}

export function loadSettings() {
    const stored = safeParse(localStorage.getItem(SETTINGS_KEY), {});
    const settings = { ...DEFAULT_SETTINGS, ...stored };
    if (!['ultra_light', 'balanced'].includes(settings.mode)) settings.mode = DEFAULT_SETTINGS.mode;
    if (!['strict', 'moderate'].includes(settings.safeSearch)) settings.safeSearch = DEFAULT_SETTINGS.safeSearch;
    return settings;
}

export function saveSettings(settings) {
    localStorage.setItem(SETTINGS_KEY, JSON.stringify(settings));
}

export function isParentUnlocked() {
    return Number(sessionStorage.getItem(GATE_KEY) || 0) > Date.now();
}

export function unlockParent() {
    sessionStorage.setItem(GATE_KEY, String(Date.now() + PARENT_UNLOCK_MINUTES * 60 * 1000));
}

export function lockParent() {
    sessionStorage.removeItem(GATE_KEY);
}

export function loadSession(key, fallback) {
    return safeParse(sessionStorage.getItem(key), fallback);
}

export function saveSession(key, value) {
    try {
        sessionStorage.setItem(key, JSON.stringify(value));
    } catch {
        // Storage full or disabled: the app still works, it just forgets on reload.
    }
}
