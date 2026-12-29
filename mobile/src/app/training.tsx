import { useState } from 'react';
import { Pressable, Switch, View } from 'react-native';
import ModelMetrics from '../components/ModelMetrics';
import { Brand, Button, Card, Empty, Field, Heading, Icon, ModePicker, Notice, Page, Row, Section, Txt, type IconName } from '../components/ui';
import { useTraining } from '../hooks/useTraining';
import { modeName, modelNames, percent } from '../lib/domain';
import type { Fusion, Model } from '../lib/types';
import { useApp } from '../state/AppContext';

const pipelines: { value: Fusion; title: string; detail: string; icon: IconName }[] = [
  { value: 'gated', title: 'Gated Fusion', detail: 'Kết hợp hình ảnh và văn bản', icon: 'layers' },
  { value: 'image_only', title: 'Image Only', detail: 'Baseline chỉ dùng khung hình', icon: 'image' },
  { value: 'text_only', title: 'Text Only', detail: 'Baseline chỉ dùng transcript', icon: 'align-left' },
];
export default function TrainingScreen() {
  const { settings } = useApp();
  return <TrainingContent key={settings.baseUrl} />;
}
function TrainingContent() {
  const { colors, settings, update } = useApp();
  const training = useTraining();
  const [fusion, setFusion] = useState<Fusion>('gated');
  const [epochs, setEpochs] = useState('20');
  const [cached, setCached] = useState(true);
  const [auto, setAuto] = useState(false);
  const [csv, setCsv] = useState('');
  const [selected, setSelected] = useState<Model | null>(null);
  const selectedCsv = training.files.some(file => file.path === csv) ? csv : training.files[0]?.path || '';
  const validEpochs = /^\d+$/.test(epochs) && Number(epochs) >= 1 && Number(epochs) <= 500;
  const locked = training.busy || Boolean(training.running) || !training.ready;
  const models = training.models.filter(model => model.mode === settings.mode);
  return <Page refreshing={training.loading} onRefresh={() => { void training.refresh(); }}>
    <Brand /><Heading eyebrow="PHÒNG THÍ NGHIỆM AI" title="Dạy AI hiểu video" subtitle="Quản lý dữ liệu, huấn luyện và theo dõi chất lượng mô hình của bạn." />
    <Notice message={training.error} onRetry={() => { training.reconnect(); void training.refresh(); }} /><Notice message={training.notice} good />
    {training.job && <Card style={{ backgroundColor: training.job.status === 'error' ? colors.dangerSoft : colors.soft, borderWidth: 0 }}>
      <Row><Icon name={training.running ? 'loader' : training.job.status === 'completed' ? 'check-circle' : 'alert-circle'} /><Txt bold>{training.job.status === 'pending' ? 'Đang chờ huấn luyện' : training.job.status === 'processing' ? 'Đang huấn luyện' : training.job.status === 'completed' ? 'Huấn luyện hoàn tất' : 'Huấn luyện thất bại'}</Txt></Row>
      <Txt muted size={11} selectable>{training.job.job_id}</Txt>
      {training.running && <><Txt size={12}>Trạng thái tự động cập nhật. Bạn có thể rời màn hình và quay lại sau.</Txt><Button compact kind="quiet" label="Kiểm tra lại trạng thái" icon="refresh-cw" onPress={training.reconnect} /></>}
      {training.job.error && <Txt size={12} color={colors.danger}>{training.job.error}</Txt>}
    </Card>}
    <Card><Row><Icon name="cpu" /><Txt bold size={16}>Cấu hình mô hình</Txt></Row><ModePicker value={settings.mode} disabled={training.busy} onChange={mode => { void update({ mode }); }} />
      <Txt muted size={11}>{settings.mode === 'balanced' ? 'ResNet50 + SimCSE PhoBERT · Ưu tiên biểu diễn tiếng Việt' : 'EfficientNet-B0 + Multilingual MiniLM · Gọn nhẹ cho CPU'}</Txt>
      <View style={{ flexDirection: 'row', flexWrap: 'wrap', gap: 9 }}>{pipelines.map(pipeline => <Pressable key={pipeline.value} accessibilityRole="button" accessibilityState={{ selected: fusion === pipeline.value, disabled: locked }} disabled={locked} onPress={() => setFusion(pipeline.value)} style={{ width: '48%', flexGrow: 1, borderRadius: 15, padding: 13, gap: 7, borderWidth: 1.5, borderColor: fusion === pipeline.value ? colors.primary : colors.border, backgroundColor: fusion === pipeline.value ? colors.soft : colors.surface }}><Icon name={pipeline.icon} size={20} /><Txt bold size={12}>{pipeline.title}</Txt><Txt size={10} muted>{pipeline.detail}</Txt></Pressable>)}</View>
      <Field label="Số epoch (1–500)" value={epochs} onChangeText={setEpochs} keyboardType="number-pad" maxLength={3} editable={!locked} />
      {!validEpochs && <Txt size={11} color={colors.danger}>Nhập số nguyên từ 1 đến 500.</Txt>}
      <Row style={{ justifyContent: 'space-between' }}><View style={{ flex: 1 }}><Txt bold size={12}>Tái sử dụng embedding</Txt><Txt muted size={11}>Bỏ qua tính toán nếu cache phù hợp</Txt></View><Switch accessibilityLabel="Tái sử dụng embedding" value={cached} onValueChange={setCached} disabled={locked} trackColor={{ true: colors.primary, false: colors.border }} /></Row>
      <Button label={training.running ? 'Đang theo dõi huấn luyện…' : 'Bắt đầu huấn luyện'} icon={training.running ? 'activity' : 'play'} loading={training.busy} disabled={locked || !validEpochs} onPress={() => { void training.train(Number(epochs), fusion, cached); }} />
    </Card>
    <Card><Row><Icon name="database" /><Txt bold size={16}>Dữ liệu huấn luyện</Txt></Row><Txt muted size={12}>Chọn CSV đã có trên máy chủ để nhập video và nhãn.</Txt>
      {training.files.length ? training.files.map(file => <Pressable key={file.path} accessibilityRole="radio" accessibilityState={{ checked: selectedCsv === file.path, disabled: locked }} disabled={locked} onPress={() => setCsv(file.path)} style={{ flexDirection: 'row', alignItems: 'center', gap: 10, padding: 12, borderRadius: 12, borderWidth: 1, borderColor: selectedCsv === file.path ? colors.primary : colors.border, backgroundColor: selectedCsv === file.path ? colors.soft : colors.bg }}><Icon name={selectedCsv === file.path ? 'check-circle' : 'file-text'} size={18} /><View style={{ flex: 1 }}><Txt bold size={12}>{file.name}</Txt><Txt muted size={10}>{(file.size / 1024).toFixed(1)} KB</Txt></View></Pressable>) : <Txt muted size={12}>{training.loading ? 'Đang tải danh sách CSV…' : 'Chưa có CSV. Thêm file vào data/raw trên máy chủ rồi làm mới.'}</Txt>}
      <Row style={{ justifyContent: 'space-between' }}><View style={{ flex: 1 }}><Txt bold size={12}>Tự huấn luyện sau khi nhập</Txt><Txt muted size={11}>Dùng chế độ {modeName(settings.mode)}</Txt></View><Switch accessibilityLabel="Tự huấn luyện sau khi nhập" value={auto} onValueChange={setAuto} disabled={locked} trackColor={{ true: colors.primary, false: colors.border }} /></Row>
      <Button label="Nhập dữ liệu" kind="secondary" icon="upload-cloud" disabled={locked || !selectedCsv} onPress={() => { void training.ingest(selectedCsv, auto); }} /><Button label="Chạy tiền xử lý" kind="quiet" icon="git-merge" disabled={locked} onPress={() => { void training.preprocess(); }} />
    </Card>
    <Section title="Thư viện mô hình" detail={`${models.length} · ${modeName(settings.mode)}`} />
    {!models.length && <Empty icon="box" title={training.loading ? 'Đang tải mô hình…' : 'Chưa có mô hình'} detail="Các phiên bản đã huấn luyện sẽ xuất hiện tại đây để bạn theo dõi và so sánh." />}
    {models.map(model => <Pressable key={model.id} accessibilityRole="button" accessibilityLabel={`Xem metrics ${modelNames[model.model_type] || model.model_type}`} onPress={() => setSelected(model)}><Card><Row style={{ justifyContent: 'space-between' }}><View style={{ flex: 1, gap: 4 }}><Txt bold>{modelNames[model.model_type] || model.model_type}</Txt><Txt size={10} muted numberOfLines={1}>{model.version}</Txt></View><Icon name="chevron-right" size={18} /></Row><Row style={{ justifyContent: 'space-between' }}><Txt size={11} color={model.is_active ? colors.primary : colors.muted}>{model.is_active ? '● Đang hoạt động' : '○ Đã lưu'}</Txt><Txt size={12} bold>Accuracy {percent(model.metrics?.accuracy)}</Txt></Row></Card></Pressable>)}
    {selected && <ModelMetrics key={selected.id} model={selected} onClose={() => setSelected(null)} />}
  </Page>;
}
