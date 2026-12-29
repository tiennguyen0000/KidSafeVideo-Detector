import { applicationId } from 'expo-application';
import { WebView } from 'react-native-webview';

export default function EmbeddedPlayer({ url }: { url: string }) {
  const isYouTube = new URL(url).hostname === 'www.youtube.com';
  // A native WebView has no referring page. YouTube requires the installed
  // app's identity, including Expo Go's own package when running there.
  const source = {
    uri: url,
    ...(isYouTube && applicationId ? { headers: { Referer: `https://${applicationId.toLowerCase()}/` } } : {}),
  };
  return <WebView source={source} style={{ flex: 1, backgroundColor: '#101E1C' }}
    allowsFullscreenVideo allowsInlineMediaPlayback javaScriptEnabled domStorageEnabled
    originWhitelist={['https://*']} />;
}
