import Feather from '@expo/vector-icons/Feather';
import React from 'react';
import { ActivityIndicator, Pressable, ScrollView, StyleSheet, Text, TextInput, View, type TextInputProps, type ViewStyle } from 'react-native';
import { SafeAreaView } from 'react-native-safe-area-context';
import { useApp } from '../state/AppContext';
import { modeName } from '../lib/domain';
import type { Mode } from '../lib/types';

export type IconName = React.ComponentProps<typeof Feather>['name'];
export function Icon({ name, color, size = 20 }: { name: IconName; color?: string; size?: number }) {
  const { colors } = useApp();
  return <Feather name={name} color={color || colors.primary} size={size} />;
}
export function Txt({ children, size = 14, muted = false, bold = false, color, style, ...props }: React.ComponentProps<typeof Text> & { size?: number; muted?: boolean; bold?: boolean; color?: string }) {
  const { colors } = useApp();
  return <Text {...props} style={[{ color: color || (muted ? colors.muted : colors.text), fontSize: size, lineHeight: size * 1.5, fontWeight: bold ? '700' : '400' }, style]}>{children}</Text>;
}
export function Page({ children, refreshing, onRefresh }: { children: React.ReactNode; refreshing?: boolean; onRefresh?: () => void }) {
  const { colors } = useApp();
  return <SafeAreaView edges={['top', 'left', 'right']} style={{ flex: 1, backgroundColor: colors.bg }}>
    <ScrollView keyboardShouldPersistTaps="handled" contentContainerStyle={s.page}>
      {onRefresh && <View style={{ alignItems: 'flex-end' }}><Button label="Làm mới" icon="refresh-cw" compact kind="quiet" loading={refreshing} onPress={onRefresh} /></View>}
      {children}
    </ScrollView>
  </SafeAreaView>;
}
export function Brand() {
  const { colors } = useApp();
  return <View style={[s.row, { flexShrink: 1 }]}><View style={[s.brandMark, { backgroundColor: colors.primary, flexShrink: 0 }]}><Icon name="shield" color={colors.bg} size={23} /></View>
    <View style={{ flexShrink: 1 }}><Txt bold size={21} numberOfLines={1}>VGuard<Txt bold size={21} color={colors.primary}>4Kids</Txt></Txt><Txt muted size={9} numberOfLines={1} style={{ letterSpacing: 1.2 }}>AN TÂM TRONG TỪNG KHUNG HÌNH</Txt></View>
  </View>;
}
export function Heading({ eyebrow, title, subtitle }: { eyebrow: string; title: string; subtitle: string }) {
  const { colors } = useApp();
  return <View style={{ gap: 5, marginTop: 9 }}><Txt size={10} bold color={colors.primary} style={{ letterSpacing: 2 }}>{eyebrow}</Txt><Txt size={29} bold>{title}</Txt><Txt muted>{subtitle}</Txt></View>;
}
export function Card({ children, style }: { children: React.ReactNode; style?: ViewStyle }) {
  const { colors } = useApp();
  return <View style={[s.card, { backgroundColor: colors.surface, borderColor: colors.border }, style]}>{children}</View>;
}
export function Row({ children, style }: { children: React.ReactNode; style?: ViewStyle }) { return <View style={[s.row, style]}>{children}</View>; }
export function Section({ title, detail }: { title: string; detail?: string }) {
  return <Row style={{ justifyContent: 'space-between' }}><Txt size={17} bold>{title}</Txt>{detail && <Txt size={12} muted>{detail}</Txt>}</Row>;
}
export function Button({ label, onPress, icon, loading = false, disabled = false, kind = 'primary', compact = false }: {
  label: string; onPress: () => void; icon?: IconName; loading?: boolean; disabled?: boolean; kind?: 'primary' | 'secondary' | 'quiet' | 'danger'; compact?: boolean;
}) {
  const { colors, settings } = useApp();
  const backgroundColor = kind === 'primary' ? colors.primary : kind === 'danger' ? colors.dangerSoft : kind === 'quiet' ? 'transparent' : colors.soft;
  const color = kind === 'primary' ? (settings.dark ? '#10342A' : '#FFFFFF') : kind === 'danger' ? colors.danger : colors.primary;
  return <Pressable accessibilityRole="button" accessibilityLabel={label} accessibilityState={{ disabled: disabled || loading, busy: loading }} disabled={disabled || loading} onPress={onPress}
    style={({ pressed }) => [{ backgroundColor, borderRadius: 15, minHeight: compact ? 38 : 50, paddingHorizontal: compact ? 12 : 18, paddingVertical: 10, opacity: disabled || loading ? 0.5 : pressed ? 0.75 : 1, flexDirection: 'row', alignItems: 'center', justifyContent: 'center', gap: 9 }]}>
    {loading ? <ActivityIndicator size="small" color={color} /> : icon && <Icon name={icon} color={color} size={compact ? 15 : 18} />}<Txt size={compact ? 12 : 14} bold color={color}>{label}</Txt>
  </Pressable>;
}
export function Field(props: TextInputProps & { label?: string }) {
  const { colors } = useApp();
  return <View style={{ gap: 7 }}>
    {props.label && <Txt size={12} bold>{props.label}</Txt>}
    <TextInput {...props} accessibilityLabel={props.accessibilityLabel || props.label || props.placeholder} placeholderTextColor={colors.muted}
      style={[{ minHeight: 50, borderWidth: 1, borderColor: colors.border, backgroundColor: colors.bg, color: colors.text, borderRadius: 14, paddingHorizontal: 15, fontSize: 14 }, props.style]} />
  </View>;
}
export function Segments<T extends string>({ value, options, onChange, disabled = false }: { value: T; options: { value: T; label: string }[]; onChange: (v: T) => void; disabled?: boolean }) {
  const { colors } = useApp();
  return <View style={[s.segments, { backgroundColor: colors.bg, borderColor: colors.border }]}>
    {options.map(option => <Pressable key={option.value} accessibilityRole="button" accessibilityState={{ selected: value === option.value, disabled }} disabled={disabled} onPress={() => onChange(option.value)}
      style={{ flex: 1, paddingVertical: 10, paddingHorizontal: 3, borderRadius: 11, alignItems: 'center', backgroundColor: value === option.value ? colors.surface : 'transparent' }}>
      <Txt size={12} bold={value === option.value} color={value === option.value ? colors.primary : colors.muted}>{option.label}</Txt>
    </Pressable>)}
  </View>;
}
export function ModePicker({ value, onChange, disabled }: { value: Mode; onChange: (mode: Mode) => void; disabled?: boolean }) {
  return <Segments value={value} onChange={onChange} disabled={disabled} options={(['ultra_light', 'balanced'] as Mode[]).map(mode => ({ value: mode, label: modeName(mode) }))} />;
}
export function Notice({ message, good = false, onRetry }: { message: string | null; good?: boolean; onRetry?: () => void }) {
  const { colors } = useApp();
  if (!message) return null;
  return <View accessibilityRole="alert" style={{ padding: 14, borderRadius: 14, gap: 8, backgroundColor: good ? colors.soft : colors.dangerSoft }}>
    <Row style={{ alignItems: 'flex-start' }}><Icon name={good ? 'check-circle' : 'alert-circle'} color={good ? colors.primary : colors.danger} size={18} /><Txt style={{ flex: 1 }} size={12} color={good ? colors.primary : colors.danger}>{message}</Txt></Row>
    {onRetry && <Button label="Thử lại" compact kind="quiet" onPress={onRetry} />}
  </View>;
}
export function Empty({ icon = 'inbox', title, detail }: { icon?: IconName; title: string; detail: string }) {
  const { colors } = useApp();
  return <Card style={{ alignItems: 'center', paddingVertical: 30 }}><View style={[s.emptyIcon, { backgroundColor: colors.soft }]}><Icon name={icon} size={27} /></View><Txt bold size={16}>{title}</Txt><Txt muted size={12} style={{ textAlign: 'center', maxWidth: 285 }}>{detail}</Txt></Card>;
}
export function Stat({ label, value, icon }: { label: string; value: string; icon: IconName }) {
  return <Card style={{ flex: 1, padding: 15 }}><Icon name={icon} size={18} /><Txt size={24} bold>{value}</Txt><Txt muted size={11}>{label}</Txt></Card>;
}
const s = StyleSheet.create({
  page: { width: '100%', maxWidth: 780, alignSelf: 'center', padding: 22, paddingBottom: 32, gap: 22 },
  row: { flexDirection: 'row', alignItems: 'center', gap: 12 },
  card: { borderRadius: 22, padding: 20, borderWidth: 1, gap: 14 },
  brandMark: { width: 43, height: 47, borderRadius: 15, alignItems: 'center', justifyContent: 'center' },
  segments: { flexDirection: 'row', padding: 4, borderRadius: 15, borderWidth: 1, gap: 3 },
  emptyIcon: { width: 62, height: 62, borderRadius: 22, alignItems: 'center', justifyContent: 'center', marginBottom: 3 },
});
