import AsyncStorage from '@react-native-async-storage/async-storage';
import React, { createContext, useContext, useEffect, useMemo, useRef, useState } from 'react';
import { ActivityIndicator, Platform, View } from 'react-native';
import { createApi } from '../lib/api';
import type { Mode } from '../lib/types';
import { normalizeBaseUrl } from '../lib/domain';

export const palettes = {
  light: { bg: '#F5F8F7', surface: '#FFFFFF', text: '#16332E', muted: '#73867F', border: '#E3EBE7', primary: '#087F69', soft: '#E5F4EE', danger: '#C84851', dangerSoft: '#FFF0F0', warm: '#FFF4DF', warmText: '#A76B12' },
  dark: { bg: '#101E1C', surface: '#192D28', text: '#EEF7F2', muted: '#9DB6AB', border: '#2C443B', primary: '#57D8B5', soft: '#203F34', danger: '#FF9BA1', dangerSoft: '#41282B', warm: '#3C3320', warmText: '#F2CE85' },
};
type Preferences = { baseUrl: string; mode: Mode; dark: boolean };
const defaultUrl = process.env.EXPO_PUBLIC_API_URL || (Platform.OS === 'android' ? 'http://10.0.2.2:8001' : 'http://localhost:8001');
const defaults: Preferences = { baseUrl: defaultUrl, mode: 'ultra_light', dark: false };
const AppContext = createContext<{
  settings: Preferences; update: (next: Partial<Preferences>) => Promise<void>;
  api: ReturnType<typeof createApi>; colors: typeof palettes.light; storageError: string | null;
} | null>(null);

export function AppProvider({ children }: { children: React.ReactNode }) {
  const [settings, setSettings] = useState(defaults);
  const settingsRef = useRef(defaults);
  const writesRef = useRef<Promise<void>>(Promise.resolve());
  const [ready, setReady] = useState(false);
  const [storageError, setStorageError] = useState<string | null>(null);
  useEffect(() => {
    let active = true;
    AsyncStorage.getItem('vguard.preferences').then(raw => {
      if (!active || !raw) return;
      const saved = JSON.parse(raw);
      const restored: Preferences = { baseUrl: typeof saved.baseUrl === 'string' ? normalizeBaseUrl(saved.baseUrl) : defaultUrl, mode: saved.mode === 'balanced' ? 'balanced' : 'ultra_light', dark: saved.dark === true };
      settingsRef.current = restored; setSettings(restored);
    }).catch(() => { if (active) setStorageError('Không đọc được cài đặt đã lưu. Đang dùng cấu hình mặc định.'); })
      .finally(() => { if (active) setReady(true); });
    return () => { active = false; };
  }, []);
  async function update(next: Partial<Preferences>) {
    const updated = { ...settingsRef.current, ...next };
    settingsRef.current = updated;
    setSettings(updated);
    const write = writesRef.current.then(() => AsyncStorage.setItem('vguard.preferences', JSON.stringify(updated)));
    writesRef.current = write.catch(() => {});
    try { await write; setStorageError(null); }
    catch { setStorageError('Cài đặt có hiệu lực trong phiên này nhưng chưa lưu được vào thiết bị.'); }
  }
  const api = useMemo(() => createApi(settings.baseUrl), [settings.baseUrl]);
  const colors = palettes[settings.dark ? 'dark' : 'light'];
  if (!ready) return <View style={{ flex: 1, backgroundColor: colors.bg, justifyContent: 'center' }}><ActivityIndicator color={colors.primary} /></View>;
  return <AppContext.Provider value={{ settings, update, api, colors, storageError }}>{children}</AppContext.Provider>;
}
export function useApp() {
  const context = useContext(AppContext);
  if (!context) throw new Error('AppProvider is required');
  return context;
}
