import { Link, NavLink } from 'react-router-dom';
import Mascot from './Mascot.jsx';

export default function Header() {
    return (
        <header className="site-header">
            <div className="container site-header__inner">
                <Link to="/" className="brand" aria-label="VGuard4Kids – về trang chủ">
                    <Mascot size={44} />
                    <span className="brand__name">
                        VGuard<span className="brand__accent">4Kids</span>
                    </span>
                </Link>
                <nav aria-label="Điều hướng chính">
                    <NavLink to="/phu-huynh" className="btn btn--dark btn--sm">
                        <span aria-hidden="true">🔒</span> Góc phụ huynh
                    </NavLink>
                </nav>
            </div>
        </header>
    );
}
