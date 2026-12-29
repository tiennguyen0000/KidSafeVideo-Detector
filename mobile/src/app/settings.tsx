import { useCallback, useEffect, useState } from 'react';
import Constants from 'expo-constants';
import { Platform, View } from 'react-native';
import { Brand, Button, Card, Field, Heading, Icon, ModePicker, Notice, Page, Row, Section, Segments, Stat, Txt } from '../components/ui';
import { messageOf } from '../lib/api';
import { categoryNames, normalizeBaseUrl } from '../lib/domain';
import type { Category, Health, Statistics } from '../lib/types';
import { useApp } from '../state/AppContext';

export default function SettingsScreen() {
  const { settings } = useApp();
  return <SettingsContent key={settings.baseUrl} />;
}
function SettingsContent() {
  const { colors, settings, update, api, storageError } = useApp();
  const [address, setAddress] = useState(settings.baseUrl);
  const [health, setHealth] = useState<Health | null>(null);
  const [stats, setStats] = useState<Statistics | null>(null);
  const [loading, setLoading] = useState(true);
  const [saving, setSaving] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [notice, setNotice] = useState<string | null>(null);
  const [refreshKey, setRefreshKey] = useState(0);
  const refresh = useCallback(() => {
    setLoading(true); setHealth(null); setStats(null); setError(null);
    setRefreshKey(key => key + 1);
  }, []);
  useEffect(() => {
    const controller = new AbortController();
    Promise.allSettled([api.health(controller.signal), api.statistics(controller.signal)]).then(([status, statistics]) => {
      if (controller.signal.aborted) return;
      const errors: string[] = [];
      if (status.status === 'fulfilled') setHealth(status.value); else errors.push(messageOf(status.reason));
      if (statistics.status === 'fulfilled') setStats(statistics.value); else errors.push(messageOf(statistics.reason));
      if (errors.length) setError([...new Set(errors)].join('\n'));
      setLoading(false);
    });
    return () => controller.abort();
  }, [api, refreshKey]);
  async function save() {
    setError(null); setNotice(null); setSaving(true);
    try {
      const baseUrl = normalizeBaseUrl(address);
      await update({ baseUrl }); setAddress(baseUrl);
      setNotice('Đã cập nhật địa chỉ API. Đang kiểm tra kết nối.');
      if (baseUrl === settings.baseUrl) refresh();
    } catch (failure) { setError(messageOf(failure)); }
    finally { setSaving(false); }
  }
  const connected = health?.status === 'healthy';
  const database = health?.database === 'connected';
  const count = (value?: number) => value === undefined || stats?.database_status === 'unavailable' ? '—' : value.toLocaleString('vi-VN');
  return <Page refreshing={loading} onRefresh={refresh}>
    <Brand /><Heading eyebrow="THEO CÁCH CỦA BẠN" title="Cài đặt" subtitle="Một không gian quen thuộc, một kết nối luôn sẵn sàng." />
    <Notice message={storageError} /><Notice message={error} onRetry={refresh} /><Notice message={notice} good />
    <Card><Row><Icon name="sun" /><Txt bold size={16}>Giao diện</Txt></Row><Txt muted size={12}>Chọn sắc độ phù hợp với bạn.</Txt><Segments value={settings.dark ? 'dark' : 'light'} onChange={value => { void update({ dark: value === 'dark' }); }} options={[{ value: 'light', label: '☀  Sáng' }, { value: 'dark', label: '☾  Tối' }]} /></Card>
    <Card><Row><Icon name="sliders" /><Txt bold size={16}>Phân tích mặc định</Txt></Row><ModePicker value={settings.mode} onChange={mode => { void update({ mode }); }} /><Txt muted size={12}>{settings.mode === 'balanced' ? 'ResNet50 + SimCSE PhoBERT, phù hợp khi ưu tiên biểu diễn ngữ nghĩa tiếng Việt.' : 'EfficientNet-B0 + Multilingual MiniLM, phù hợp với máy chủ dùng CPU.'}</Txt></Card>
    <Card><Row><Icon name="server" /><Txt bold size={16}>Kết nối máy chủ</Txt></Row><Field label="Địa chỉ API" value={address} onChangeText={setAddress} placeholder="http://192.168.1.10:8001" autoCapitalize="none" autoCorrect={false} keyboardType="url" onSubmitEditing={() => { void save(); }} />
      <Txt muted size={11}>Điện thoại thật: dùng IP LAN của máy chạy backend, cổng 8001 và cùng mạng Wi-Fi. {Platform.OS === 'android' ? 'Android Emulator: http://10.0.2.2:8001.' : 'Simulator hoặc trình duyệt trên máy chủ: http://localhost:8001.'}</Txt>
      <Button label="Lưu và kết nối" icon="link" onPress={() => { void save(); }} loading={saving} />
      <View style={{ height: 1, backgroundColor: colors.border }} />
      {[{ name: 'FastAPI', detail: connected ? 'Đã kết nối' : loading ? 'Đang kiểm tra' : 'Chưa kết nối', good: connected }, { name: 'Cơ sở dữ liệu', detail: database ? 'Đã kết nối' : loading ? 'Đang kiểm tra' : 'Chưa kết nối', good: database }].map(service => <Row key={service.name} style={{ justifyContent: 'space-between' }}><Txt size={12}>{service.name}</Txt><Row style={{ gap: 6 }}><View style={{ width: 6, height: 6, borderRadius: 3, backgroundColor: service.good ? colors.primary : colors.muted }} /><Txt size={11} color={service.good ? colors.primary : colors.muted}>{service.detail}</Txt></Row></Row>)}
    </Card>
    <Section title="Tổng quan hệ thống" detail="Dữ liệu từ máy chủ" />
    <Row><Stat icon="film" label="Video trong hệ thống" value={count(stats?.total_videos)} /><Stat icon="check-square" label="Lượt phân loại" value={count(stats?.total_predictions)} /></Row>
    <Card><Row style={{ justifyContent: 'space-between' }}><Row><Icon name="clock" size={17} /><Txt size={12}>Đang chờ phân loại</Txt></Row><Txt bold>{count(stats?.inference_queue_length)}</Txt></Row>
      {stats?.database_status === 'unavailable' && <Txt size={11} color={colors.danger}>API đang hoạt động nhưng cơ sở dữ liệu chưa sẵn sàng.</Txt>}
      {Object.entries(stats?.videos_by_label || {}).filter(([label]) => label in categoryNames).map(([label, value]) => <Row key={label} style={{ justifyContent: 'space-between' }}><Txt size={12} muted>{categoryNames[label as Category]}</Txt><Txt size={12} bold>{value.toLocaleString('vi-VN')}</Txt></Row>)}
    </Card>
    <Card style={{ alignItems: 'center', backgroundColor: colors.soft, borderWidth: 0 }}><Icon name="shield" size={28} /><Txt size={16} bold>VGuard4Kids</Txt><Txt size={11} muted style={{ textAlign: 'center' }}>Nhận diện nội dung video không phù hợp với trẻ em bằng AI đa phương thức.</Txt><Txt size={10} muted>Phiên bản {Constants.expoConfig?.version} · UIT — VNU-HCM</Txt></Card>
  </Page>;
}
