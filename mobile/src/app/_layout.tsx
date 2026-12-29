import { Tabs } from 'expo-router';
import { StatusBar } from 'expo-status-bar';
import { SafeAreaProvider, useSafeAreaInsets } from 'react-native-safe-area-context';
import { Icon } from '../components/ui';
import { AppProvider, useApp } from '../state/AppContext';

function Navigation() {
  const { colors, settings } = useApp();
  const insets = useSafeAreaInsets();
  return <>
    <StatusBar style={settings.dark ? 'light' : 'dark'} />
    <Tabs screenOptions={{ headerShown: false, sceneStyle: { backgroundColor: colors.bg }, tabBarActiveTintColor: colors.primary, tabBarInactiveTintColor: colors.muted,
      tabBarStyle: { backgroundColor: colors.surface, borderTopColor: colors.border, height: 65 + Math.max(insets.bottom, 10), paddingTop: 10, paddingBottom: Math.max(insets.bottom, 10) },
      tabBarLabelStyle: { fontSize: 10, fontWeight: '600', marginTop: 3 }, tabBarHideOnKeyboard: true }}>
      <Tabs.Screen name="index" options={{ title: 'Khám phá', tabBarIcon: ({ focused }) => <Icon name="compass" color={focused ? colors.primary : colors.muted} size={22} /> }} />
      <Tabs.Screen name="training" options={{ title: 'Huấn luyện', tabBarIcon: ({ focused }) => <Icon name="cpu" color={focused ? colors.primary : colors.muted} size={22} /> }} />
      <Tabs.Screen name="settings" options={{ title: 'Cài đặt', tabBarIcon: ({ focused }) => <Icon name="sliders" color={focused ? colors.primary : colors.muted} size={22} /> }} />
    </Tabs>
  </>;
}
export default function RootLayout() {
  return <SafeAreaProvider><AppProvider><Navigation /></AppProvider></SafeAreaProvider>;
}
