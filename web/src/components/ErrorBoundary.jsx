import { Component } from 'react';
import Mascot from './Mascot.jsx';

export default class ErrorBoundary extends Component {
    constructor(props) {
        super(props);
        this.state = { failed: false };
    }

    static getDerivedStateFromError() {
        return { failed: true };
    }

    componentDidCatch(error, info) {
        console.error('UI error', error, info);
    }

    render() {
        if (!this.state.failed) return this.props.children;
        return (
            <main className="container empty">
                <Mascot mood="oops" size={120} />
                <h1>Ối, có lỗi rồi!</h1>
                <p>Trang gặp sự cố. Hãy tải lại trang nhé.</p>
                <button type="button" className="btn btn--primary" onClick={() => window.location.reload()}>
                    Tải lại trang
                </button>
            </main>
        );
    }
}
