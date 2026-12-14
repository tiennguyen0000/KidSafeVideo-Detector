import { defineConfig } from 'vite';
import react from '@vitejs/plugin-react';

// Served by nginx under /web (see docker/nginx/frontend.conf).
export default defineConfig({
    base: '/web/',
    plugins: [react()],
    server: {
        port: 5174,
        host: true,
        proxy: {
            '/api': { target: 'http://localhost:8001', changeOrigin: true },
            '/health': { target: 'http://localhost:8001', changeOrigin: true },
        },
    },
    build: {
        outDir: 'dist',
        assetsDir: 'assets',
        sourcemap: false,
    },
});
