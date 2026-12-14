import { useMemo, useState } from 'react';
import { unlockParent, PARENT_UNLOCK_MINUTES } from '../lib/settings.js';

function makeQuestion() {
    const a = 6 + Math.floor(Math.random() * 4); // 6..9
    const b = 6 + Math.floor(Math.random() * 4);
    return { a, b, answer: a * b };
}

/** Simple adult check, the usual pattern in apps for children. Not a security boundary. */
export default function ParentGate({ onUnlock }) {
    const [question, setQuestion] = useState(makeQuestion);
    const [value, setValue] = useState('');
    const [error, setError] = useState('');
    const words = useMemo(() => `${question.a} nhân ${question.b}`, [question]);

    const submit = (e) => {
        e.preventDefault();
        if (Number(value) === question.answer) {
            unlockParent();
            onUnlock();
            return;
        }
        setError('Chưa đúng rồi. Hãy thử câu khác nhé.');
        setQuestion(makeQuestion());
        setValue('');
    };

    return (
        <section className="panel gate" aria-labelledby="gate-title">
            <h1 id="gate-title" className="panel__title">
                <span aria-hidden="true">🔒</span> Góc phụ huynh
            </h1>
            <p>Khu vực này dành cho bố mẹ. Hãy trả lời câu hỏi sau để tiếp tục.</p>
            <form onSubmit={submit} className="gate__form">
                <label htmlFor="gate-answer" className="gate__question">
                    {question.a} × {question.b} = ?<span className="sr-only"> ({words} bằng bao nhiêu)</span>
                </label>
                <div className="field-row">
                    <input
                        id="gate-answer"
                        className="input"
                        inputMode="numeric"
                        pattern="[0-9]*"
                        autoComplete="off"
                        value={value}
                        onChange={(e) => setValue(e.target.value.replace(/\D/g, '').slice(0, 3))}
                        aria-describedby={error ? 'gate-error' : undefined}
                    />
                    <button className="btn btn--dark" type="submit" disabled={!value}>
                        Vào
                    </button>
                </div>
                {error && (
                    <p id="gate-error" className="form-error" role="alert">
                        {error}
                    </p>
                )}
            </form>
            <p className="hint">Sau khi vào, khu vực này mở trong {PARENT_UNLOCK_MINUTES} phút trên thiết bị này.</p>
        </section>
    );
}
