import { useEffect, useState } from 'react';
import { ActivityIndicator, View } from 'react-native';
import { messageOf } from '../lib/api';
import { percent } from '../lib/domain';
import type { ErrorAnalysis, GateAnalysis, Model } from '../lib/types';
import { useApp } from '../state/AppContext';
import { Card, Empty, Notice, Row, Section, Txt } from './ui';

export default function ModelAnalysis({ model, split, kind }: { model: Model; split: string; kind: 'errors' | 'gates' }) {
  const { api, colors } = useApp();
  const [errors, setErrors] = useState<ErrorAnalysis | null>(null);
  const [gates, setGates] = useState<GateAnalysis | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [loading, setLoading] = useState(true);
  const [attempt, setAttempt] = useState(0);
  const gated = model.model_type === 'fusion_gated';
  useEffect(() => {
    const controller = new AbortController();
    async function load() {
      try {
        if (kind === 'errors') {
          const data = await api.errorAnalysis(model.id, split, controller.signal);
          if (!controller.signal.aborted) setErrors(data);
        } else if (gated) {
          const data = await api.gates(model.id, split, controller.signal);
          if (!controller.signal.aborted) setGates(data);
        }
      } catch (failure) { if (!controller.signal.aborted) setError(messageOf(failure)); }
      finally { if (!controller.signal.aborted) setLoading(false); }
    }
    void load(); return () => controller.abort();
  }, [api, model.id, split, kind, gated, attempt]);
  if (loading) return <ActivityIndicator color={colors.primary} style={{ margin: 25 }} />;
  if (error) return <Notice message={error} onRetry={() => { setError(null); setLoading(true); setAttempt(value => value + 1); }} />;
  if (kind === 'gates' && !gated) return <Empty title="Không có gate weights" detail="Phân tích gate chỉ áp dụng cho Gated Fusion." />;
  return <>
    {kind === 'errors' && errors && <>
      <Card><Section title="Chất lượng dữ liệu" /><Txt muted size={11}>Thống kê do máy chủ trả về theo mode; một số số liệu tổng hợp không giới hạn theo checkpoint hay split.</Txt>{[{ label: 'Tổng video', value: errors.data_quality?.total_videos }, { label: 'Thiếu transcript', value: errors.data_quality?.empty_transcript_count }, { label: 'Dữ liệu đầy đủ', value: errors.data_quality?.complete_data_count }].map(item => <Row key={item.label} style={{ justifyContent: 'space-between' }}><Txt size={12} muted>{item.label}</Txt><Txt size={12} bold>{item.value ?? '—'}</Txt></Row>)}</Card>
      <Card><Section title="Các cặp nhầm lẫn" />{errors.misclassification_patterns?.length ? errors.misclassification_patterns.map((pattern, index) => <Row key={index} style={{ justifyContent: 'space-between' }}><View style={{ flex: 1 }}><Txt bold size={12}>{pattern.true_label} → {pattern.pred_label}</Txt><Txt muted size={10}>Độ tin cậy trung bình {percent(pattern.avg_confidence)}</Txt></View><Txt bold size={13}>{pattern.count}</Txt></Row>) : <Txt muted size={12}>Chưa có mẫu nhầm lẫn được ghi nhận.</Txt>}</Card>
      {errors.insights?.map((insight, index) => <Card key={index}><Txt size={12}>{insight.message}</Txt></Card>)}
    </>}
    {kind === 'gates' && gates && <>
      {gates.error ? <Empty icon="layers" title="Chưa có thống kê gate" detail={gates.error} /> : <Card><Section title="Trọng số fusion" detail={`Split: ${gates.split || split}`} /><Txt muted size={11}>Xanh: ảnh · Vàng: văn bản. Đây là thống kê gate bên trong model, không phải tỷ lệ đóng góp nhân quả của từng phương thức.</Txt>{Object.entries(gates.per_class || {}).map(([label, stats]) => <View key={label} style={{ gap: 7 }}><Row style={{ justifyContent: 'space-between' }}><Txt bold size={12}>{label}</Txt><Txt muted size={10}>{stats.count} mẫu</Txt></Row>{stats.img_weight !== null && stats.txt_weight !== null ? <><View style={{ flexDirection: 'row', height: 9, borderRadius: 5, overflow: 'hidden', backgroundColor: colors.border }}><View style={{ flex: Math.max(0, stats.img_weight), backgroundColor: colors.primary }} /><View style={{ flex: Math.max(0, stats.txt_weight), backgroundColor: '#DDB968' }} /></View><Row style={{ justifyContent: 'space-between' }}><Txt size={10} muted>Ảnh {percent(stats.img_weight)}</Txt><Txt size={10} muted>Văn bản {percent(stats.txt_weight)}</Txt></Row></> : <Txt size={11} muted>Chưa có dữ liệu cho nhóm này.</Txt>}</View>)}</Card>}
    </>}
  </>;
}
