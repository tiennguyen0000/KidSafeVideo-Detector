import { useEffect, useState } from 'react';
import { getHealth } from '../api/client.js';

/** Shows a friendly banner when the backend cannot be reached. Re-checks every 30 s. */
export default function SystemStatus() {
    const [down, setDown] = useState(false);

    useEffect(() => {
        let alive = true;
        const check = async () => {
            try {
                const health = await getHealth();
                if (alive) setDown(health?.database !== 'connected');
            } catch {
                if (alive) setDown(true);
            }
        };
        check();
        const timer = setInterval(check, 30000);
        return () => {
            alive = false;
            clearInterval(timer);
        };
    }, []);

    if (!down) return null;
    return (
        <div className="banner banner--warn" role="status">
            <div className="container">
                <span aria-hidden="true">🛠️</span> Hệ thống đang bảo trì hoặc mất kết nối. Một số chức năng có thể chưa dùng được.
            </div>
        </div>
    );
}
