import { useState } from 'react';
import { ActivityIndicator, Image, Linking, Modal, Pressable, View } from 'react-native';
import { SafeAreaView } from 'react-native-safe-area-context';
import { categoryNames, embedUrl, percent, playableUrl } from '../lib/domain';
import type { Prediction, Video } from '../lib/types';
import { useApp } from '../state/AppContext';
import { Button, Card, Icon, Notice, Row, Txt } from './ui';
import EmbeddedPlayer from './EmbeddedPlayer';

export default function VideoCard({ video, result, onRetry }: { video: Video; result?: Prediction; onRetry: () => void }) {
  const { colors } = useApp();
  const [revealed, setRevealed] = useState(false);
  const [open, setOpen] = useState(false);
  const [linkError, setLinkError] = useState<string | null>(null);
  const done = result?.status === 'completed' && Boolean(result.prediction);
  const failed = result?.status === 'error';
  const safe = done && result.prediction === 'Safe';
  const allowed = done && (safe || revealed);
  const source = playableUrl(video); const embed = embedUrl(video);
  const progress = result?.status === 'checking_cache' ? 'Đang kiểm tra kết quả đã lưu' : result?.stage === 'ingestion' ? 'Đang tải video để phân tích' : result?.stage === 'preprocessing' ? 'Đang xử lý hình ảnh và lời nói' : 'Đang kiểm tra độ an toàn';
  const label = done && result.prediction ? categoryNames[result.prediction] || result.prediction : failed ? 'Chưa phân loại' : 'Đang phân tích';
  return <>
    <Card style={{ padding: 0, overflow: 'hidden' }}>
      <View style={{ aspectRatio: 16 / 9, backgroundColor: colors.soft, overflow: 'hidden' }}>
        {video.thumbnail ? <Image source={{ uri: video.thumbnail }} blurRadius={allowed ? 0 : 22} style={{ width: '100%', height: '100%', opacity: allowed ? 1 : 0.3 }} /> : null}
        {!allowed ? <View style={{ position: 'absolute', inset: 0, alignItems: 'center', justifyContent: 'center', gap: 8, padding: 18 }}>
          {done || failed ? <Icon name={failed ? 'alert-circle' : 'shield'} size={28} color={failed ? colors.muted : colors.danger} /> : <ActivityIndicator color={colors.primary} />}
          <Txt bold size={14}>{done ? 'Nội dung đã được che' : failed ? 'Chưa có kết quả' : progress}</Txt>
          {done && <Button compact kind="danger" label="Vẫn xem nội dung" icon="eye" onPress={() => setRevealed(true)} />}
        </View> : <Pressable accessibilityRole="button" accessibilityLabel={`Xem ${video.title}`} disabled={!source} onPress={() => setOpen(true)} style={{ position: 'absolute', inset: 0, alignItems: 'center', justifyContent: 'center' }}><View style={{ padding: 16, borderRadius: 40, backgroundColor: '#FFFFFFE6' }}><Icon name="play" size={24} color="#087F69" /></View></Pressable>}
        <View style={{ position: 'absolute', top: 12, left: 12, borderRadius: 8, paddingVertical: 4, paddingHorizontal: 8, backgroundColor: '#FFFFFFEE' }}><Txt size={10} color="#16332E" bold>{video.platform === 'tiktok' ? 'TIKTOK' : 'YOUTUBE'}</Txt></View>
      </View>
      <View style={{ padding: 16, paddingTop: 0, gap: 9 }}>
        <Row style={{ justifyContent: 'space-between' }}><View style={{ flexDirection: 'row', alignItems: 'center', gap: 5, paddingVertical: 4, paddingHorizontal: 8, borderRadius: 8, backgroundColor: safe ? colors.soft : done ? colors.dangerSoft : colors.bg }}><Icon name={safe ? 'check-circle' : done ? 'shield-off' : 'clock'} size={12} color={safe ? colors.primary : done ? colors.danger : colors.muted} /><Txt bold size={11} color={safe ? colors.primary : done ? colors.danger : colors.muted}>{label}</Txt></View><Txt muted size={11}>{done ? percent(result.confidence) : ''}</Txt></Row>
        <Txt bold size={14} numberOfLines={2}>{video.title}</Txt>
        <Txt muted size={11}>{video.channel_title || video.channel || 'Video'}{video.views !== undefined ? ` · ${video.views.toLocaleString('vi-VN')} lượt xem` : ''}</Txt>
        {result?.source === 'feature_store' && <Txt size={10} muted>Nhãn có sẵn trong bộ dữ liệu</Txt>}
        {failed && <><Txt size={11} color={colors.danger}>{result.message || result.error || 'Phân loại thất bại.'}</Txt><Button label="Thử lại" compact kind="secondary" icon="refresh-cw" onPress={onRetry} /></>}
      </View>
    </Card>
    <Modal visible={open} animationType="slide" onRequestClose={() => setOpen(false)}>
      <SafeAreaView style={{ flex: 1, backgroundColor: colors.bg }}><View style={{ flex: 1, padding: 20, gap: 20 }}>
        <Row style={{ justifyContent: 'space-between' }}><Txt bold style={{ flex: 1 }} numberOfLines={2}>{video.title}</Txt><Button label="Đóng" compact kind="quiet" icon="x" onPress={() => setOpen(false)} /></Row>
        <View style={{ aspectRatio: video.platform === 'tiktok' ? 9 / 14 : 16 / 9, minHeight: 200, maxHeight: '70%', overflow: 'hidden', borderRadius: 18, backgroundColor: colors.soft }}>{open && embed ? <EmbeddedPlayer url={embed} /> : <Txt style={{ padding: 20 }}>Mở video gốc để xem nội dung này.</Txt>}</View>
        <Notice message={linkError} />
        <Button label="Mở video gốc" kind="secondary" icon="external-link" disabled={!source} onPress={() => { if (source) Linking.openURL(source).catch(() => setLinkError('Không mở được video trên thiết bị này.')); }} />
      </View></SafeAreaView>
    </Modal>
  </>;
}
