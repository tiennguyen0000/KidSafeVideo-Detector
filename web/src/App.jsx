import { Link, Route, Routes } from 'react-router-dom';
import Header from './components/Header.jsx';
import SystemStatus from './components/SystemStatus.jsx';
import HomePage from './pages/HomePage.jsx';
import ParentPage from './pages/ParentPage.jsx';
import Mascot from './components/Mascot.jsx';
import Decorations from './components/Decorations.jsx';

function NotFound() {
    return (
        <main id="main" className="container empty">
            <Mascot mood="oops" size={110} />
            <h1>Không tìm thấy trang này</h1>
            <Link to="/" className="btn btn--primary">
                Về trang chủ
            </Link>
        </main>
    );
}

export default function App() {
    return (
        <>
            <a href="#main" className="skip-link">
                Bỏ qua tới nội dung chính
            </a>
            <Decorations />
            <Header />
            <SystemStatus />
            <Routes>
                <Route path="/" element={<HomePage />} />
                <Route path="/phu-huynh" element={<ParentPage />} />
                <Route path="*" element={<NotFound />} />
            </Routes>
            <footer className="site-footer">
                <div className="container">
                    VGuard4Kids · Mỗi video đều được kiểm tra trước khi bé xem.
                </div>
            </footer>
        </>
    );
}
