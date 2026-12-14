import { useEffect, useState } from 'react';

export default function SearchBox({ initialValue = '', busy = false, onSearch }) {
    const [value, setValue] = useState(initialValue);
    useEffect(() => setValue(initialValue), [initialValue]);

    const submit = (event) => {
        event.preventDefault();
        if (value.trim() && !busy) onSearch(value);
    };

    return (
        <form className="search" role="search" onSubmit={submit}>
            <label htmlFor="kid-search" className="sr-only">
                Tìm video
            </label>
            <input
                id="kid-search"
                className="search__input"
                type="search"
                value={value}
                maxLength={120}
                autoComplete="off"
                placeholder="Tìm video hoạt hình, khoa học, âm nhạc…"
                onChange={(e) => setValue(e.target.value)}
            />
            <button className="search__button" type="submit" disabled={busy || !value.trim()} aria-label="Tìm kiếm">
                {busy ? <span className="spinner spinner--light" aria-hidden="true" /> : <span aria-hidden="true">🔍</span>}
                <span className="search__button-text">Tìm</span>
            </button>
        </form>
    );
}
