import { useEffect, useState } from 'react';
import { ActivityIndicator, Modal, ScrollView, View } from 'react-native';
import { SafeAreaView } from 'react-native-safe-area-context';
import { messageOf } from '../lib/api';
import { categories, modelNames, percent } from '../lib/domain';
import type { Model, ModelMetrics as MetricsResponse } from '../lib/types';
import { useApp } from '../state/AppContext';
import { Button, Card, Empty, Notice, Row, Section, Segments, Stat, Txt } from './ui';
import ModelAnalysis from './ModelAnalysis';

export default function ModelMetrics({ model, onClose }: { model: Model; onClose: () => void }) {
  const { api, colors } = useApp();
  const [data, setData] = useState<MetricsResponse | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [split, setSplit] = useState<'train' | 'val' | 'test'>('val');
  const [tab, setTab] = useState<'metrics' | 'errors' | 'gates'>('metrics');
  const [attempt, setAttempt] = useState(0);
  useEffect(() => {
    const controller = new AbortController();
    api.metrics(model.id, controller.signal).then(response => { if (!controller.signal.aborted) setData(response); }).catch(failure => { if (!controller.signal.aborted) setError(messageOf(failure)); });
    return () => controller.abort();
  }, [api, model.id, attempt]);
  const epochs = data?.epochs.filter(epoch => epoch[split]) || [];
  const best = epochs.find(epoch => epoch.epoch === data?.summary.best_epoch)?.[split] || epochs[epochs.length - 1]?.[split];
  const matrix = best?.confusion_matrix;
  return <Modal visible animationType="slide" onRequestClose={onClose}>
    <SafeAreaView style={{ flex: 1, backgroundColor: colors.bg }}><ScrollView contentContainerStyle={{ padding: 22, gap: 20, width: '100%', maxWidth: 780, alignSelf: 'center' }}>
      <Row style={{ justifyContent: 'space-between' }}><View style={{ flex: 1 }}><Txt bold size={23}>Hiệu quả mô hình</Txt><Txt muted size={12}>{modelNames[model.model_type] || model.model_type} · #{model.id}</Txt></View><Button label="Đóng" icon="x" kind="quiet" compact onPress={onClose} /></Row>
      <Notice message={error} onRetry={() => { setData(null); setError(null); setAttempt(value => value + 1); }} />
      {!data && !error && <ActivityIndicator color={colors.primary} style={{ margin: 40 }} />}
      {data && <>
        <Segments value={tab} onChange={setTab} options={[{ value: 'metrics', label: 'Metrics' }, { value: 'errors', label: 'Phân tích lỗi' }, { value: 'gates', label: 'Gate weights' }]} />
        <Segments value={split} onChange={setSplit} options={[{ value: 'train', label: 'Train' }, { value: 'val', label: 'Validation' }, { value: 'test', label: 'Test' }]} />
        {tab === 'metrics' ? <>
        <Row><Stat label="Accuracy" value={percent(best?.accuracy)} icon="target" /><Stat label="F1 score" value={percent(best?.f1)} icon="activity" /></Row>
        <Card><Section title="Các chỉ số" /><Row style={{ justifyContent: 'space-between' }}><Txt muted>Precision</Txt><Txt bold>{percent(best?.precision)}</Txt></Row><Row style={{ justifyContent: 'space-between' }}><Txt muted>Recall</Txt><Txt bold>{percent(best?.recall)}</Txt></Row><Row style={{ justifyContent: 'space-between' }}><Txt muted>Epoch tốt nhất</Txt><Txt bold>{data.summary.best_epoch ?? '—'}</Txt></Row></Card>
        {epochs.length > 0 ? <Card><Section title="Accuracy theo epoch" /><Txt muted size={11}>Chiều cao cột từ 0 đến 100% · {split}</Txt>
          <ScrollView horizontal showsHorizontalScrollIndicator contentContainerStyle={{ gap: 12, paddingBottom: 10 }}>
            {epochs.map(epoch => <View key={epoch.epoch} accessibilityLabel={`Epoch ${epoch.epoch}: ${percent(epoch[split]?.accuracy)}`} style={{ width: 40, alignItems: 'center', gap: 6 }}><Txt size={8} muted>{percent(epoch[split]?.accuracy)}</Txt><View style={{ height: 115, width: 23, borderRadius: 6, backgroundColor: colors.soft, justifyContent: 'flex-end', overflow: 'hidden' }}><View style={{ height: `${Math.max(0, Math.min(1, epoch[split]?.accuracy || 0)) * 100}%`, backgroundColor: colors.primary, borderRadius: 6 }} /></View><Txt muted size={10}>{epoch.epoch}</Txt></View>)}
          </ScrollView>
        </Card> : <Empty icon="bar-chart-2" title="Chưa có metrics cho tập này" detail="Metrics sẽ xuất hiện khi máy chủ ghi nhận dữ liệu đánh giá." />}
        {matrix && <Card><Section title="Ma trận nhầm lẫn" /><Txt muted size={11}>Hàng: nhãn thật · Cột: nhãn dự đoán</Txt><ScrollView horizontal><View style={{ gap: 5 }}><Row style={{ gap: 4 }}><View style={{ width: 75 }} />{categories.map(label => <Txt key={label} size={9} muted style={{ width: 62, textAlign: 'center' }}>{label}</Txt>)}</Row>{matrix.map((values, row) => <Row key={row} style={{ gap: 4 }}><Txt size={10} style={{ width: 75 }}>{categories[row]}</Txt>{values.map((value, column) => <View key={column} style={{ width: 62, paddingVertical: 13, borderRadius: 8, backgroundColor: row === column ? colors.soft : colors.bg }}><Txt size={12} bold color={row === column ? colors.primary : colors.muted} style={{ textAlign: 'center' }}>{value}</Txt></View>)}</Row>)}</View></ScrollView></Card>}
        </> : <ModelAnalysis key={`${model.id}:${split}:${tab}`} model={model} split={split} kind={tab} />}
      </>}
    </ScrollView></SafeAreaView>
  </Modal>;
}
