import { LinearGradient } from 'expo-linear-gradient';
import { useState } from 'react';
import { Keyboard, Pressable, View } from 'react-native';
import { router } from 'expo-router';
import VideoCard from '../components/VideoCard';
import { Brand, Button, Card, Empty, Field, Icon, ModePicker, Notice, Page, Row, Section, Segments, Txt } from '../components/ui';
import { useInference } from '../hooks/useInference';
import { selectVideoType, videoId } from '../lib/domain';
import type { VideoType } from '../lib/types';
import { useApp } from '../state/AppContext';

export default function ExploreScreen() {
  const { settings } = useApp();
  return <ExploreContent key={`${settings.baseUrl}:${settings.mode}`} />;
}
function ExploreContent() {
  const { colors, settings, update } = useApp();
  const [keyword, setKeyword] = useState('');
  const [type, setType] = useState<VideoType>('all');
  const [filter, setFilter] = useState<'all' | 'safe' | 'harmful'>('all');
  const [searched, setSearched] = useState(false);
  const inference = useInference();
  const busy = inference.phase !== 'idle';
  const selection = selectVideoType(inference.videos, type);
  const matching = selection.videos;
  const visible = matching.filter(video => filter === 'all' || (inference.results[videoId(video)]?.status === 'completed' && (filter === 'safe' ? inference.results[videoId(video)]?.prediction === 'Safe' : inference.results[videoId(video)]?.prediction !== 'Safe')));
  const safeCount = matching.filter(video => inference.results[videoId(video)]?.prediction === 'Safe').length;
  const completedCount = matching.filter(video => inference.results[videoId(video)]?.status === 'completed').length;
  const failedCount = matching.filter(video => inference.results[videoId(video)]?.status === 'error').length;
  function submit(value = keyword) { if (value.trim()) { Keyboard.dismiss(); setSearched(true); setFilter('all'); void inference.search(value, type); } }
  return <Page>
    <Row style={{ justifyContent: 'space-between' }}><Brand /><Pressable accessibilityRole="button" accessibilityLabel="Mở cài đặt" onPress={() => router.push('/settings')} style={{ width: 43, height: 43, borderRadius: 16, backgroundColor: colors.surface, alignItems: 'center', justifyContent: 'center', borderWidth: 1, borderColor: colors.border }}><Icon name="sliders" size={19} /></Pressable></Row>
    <LinearGradient colors={['#086E5D', '#149D7B']} start={{ x: 0, y: 0 }} end={{ x: 1, y: 1 }} style={{ padding: 24, borderRadius: 26, gap: 12, overflow: 'hidden' }}>
      <View style={{ position: 'absolute', right: -35, top: -30, width: 160, height: 160, borderRadius: 100, borderWidth: 25, borderColor: '#FFFFFF0B' }} />
      <Row><View style={{ width: 6, height: 6, borderRadius: 3, backgroundColor: '#AAE8C6' }} /><Txt size={10} bold color="#D1EDE2" style={{ letterSpacing: 1.6 }}>KHÔNG GIAN SỐ AN TOÀN HƠN</Txt></Row>
      <Txt size={29} bold color="#FFFFFF" style={{ lineHeight: 38 }}>Khám phá video.{`\n`}An tâm cho trẻ.</Txt>
      <Txt size={12} color="#D1EDE2" style={{ maxWidth: 260 }}>Cùng AI nhận diện nội dung phù hợp qua hình ảnh và lời nói.</Txt>
      <Row style={{ marginTop: 4 }}><View style={{ padding: 7, borderRadius: 9, backgroundColor: '#FFFFFF17' }}><Icon name="shield" size={14} color="#D1EDE2" /></View><Txt size={11} color="#D1EDE2">Phân loại 4 nhóm nội dung</Txt></Row>
    </LinearGradient>
    <Card>
      <Section title="Bạn muốn xem gì?" />
      <Segments value={type} onChange={setType} options={[{ value: 'all', label: 'Tất cả' }, { value: 'regular', label: 'Video thường' }, { value: 'short', label: 'Shorts / TikTok' }]} />
      <Field placeholder="Tìm video, chủ đề yêu thích…" value={keyword} onChangeText={setKeyword} onSubmitEditing={() => submit()} returnKeyType="search" maxLength={180} />
      <Button label={inference.phase === 'searching' ? 'Đang tìm kiếm…' : 'Tìm và kiểm tra video'} icon="search" onPress={() => submit()} loading={inference.phase === 'searching'} disabled={!keyword.trim()} />
      <View style={{ gap: 8 }}><Txt muted size={11}>Chế độ phân tích</Txt><ModePicker value={settings.mode} onChange={mode => { setSearched(false); void update({ mode }); }} /></View>
    </Card>
    <Notice message={inference.error} onRetry={() => submit()} />
    {!searched && inference.videos.length === 0 ? <>
      <Section title="Một chút cảm hứng" detail="Chạm để khám phá" />
      <Row style={{ flexWrap: 'wrap', gap: 8 }}>{['Khoa học vui', 'Thế giới động vật', 'Kỹ năng sống', 'Truyện thiếu nhi'].map(topic => <Pressable key={topic} accessibilityRole="button" onPress={() => { setKeyword(topic); submit(topic); }} style={{ paddingHorizontal: 14, paddingVertical: 10, borderRadius: 20, backgroundColor: colors.surface, borderWidth: 1, borderColor: colors.border }}><Txt size={12}>{topic} <Txt color={colors.primary}>↗</Txt></Txt></Pressable>)}</Row>
      <Card style={{ backgroundColor: colors.soft, borderWidth: 0 }}><Row style={{ alignItems: 'flex-start' }}><Icon name="eye-off" size={21} /><View style={{ flex: 1, gap: 4 }}><Txt bold size={13}>Khám phá có chọn lọc</Txt><Txt muted size={12}>Video được che trong lúc kiểm tra. Kết quả AI hỗ trợ bạn lựa chọn nội dung trước khi cho trẻ xem.</Txt></View></Row></Card>
    </> : <>
      <Section title="Kết quả khám phá" detail={`${matching.length} video · ${safeCount} an toàn`} />
      {selection.usedFallback && <Notice good message={`Kết quả không có ${type === 'regular' ? 'video thường' : 'Shorts / TikTok'}. Đang hiển thị tất cả ${inference.videos.length} video tìm được.`} />}
      {busy && <Card style={{ backgroundColor: colors.soft, borderWidth: 0 }}><Txt bold size={12}>{inference.phase === 'searching' ? 'Đang tìm video phù hợp với từ khóa…' : `${completedCount}/${matching.length} video đã có kết quả${failedCount ? ` · ${failedCount} lỗi` : ''}`}</Txt><Txt muted size={11}>{inference.phase === 'searching' ? 'Danh sách sẽ xuất hiện ngay khi tìm thấy video.' : 'Kết quả có sẵn được dùng ngay. Các video còn lại cập nhật độc lập khi xử lý xong.'}</Txt><Button label="Dừng theo dõi" kind="quiet" compact onPress={inference.stop} /></Card>}
      {matching.length > 0 && <Segments value={filter} onChange={setFilter} options={[{ value: 'all', label: 'Tất cả' }, { value: 'safe', label: 'An toàn' }, { value: 'harmful', label: 'Cần chú ý' }]} />}
      {visible.map(video => <VideoCard key={`${settings.mode}-${videoId(video)}`} video={video} result={inference.results[videoId(video)]} onRetry={() => { void inference.retry(video); }} />)}
      {!busy && visible.length === 0 && !inference.error && <Empty icon="search" title="Chưa có video phù hợp" detail="Thử từ khóa khác, đổi loại video hoặc chọn bộ lọc Tất cả." />}
    </>}
    <Txt size={10} muted style={{ textAlign: 'center' }}>VGuard4Kids · Đồng hành cùng gia đình trên không gian số</Txt>
  </Page>;
}
