export default function EmbeddedPlayer({ url }: { url: string }) {
  return <iframe src={url} title="Trình phát video" referrerPolicy="strict-origin-when-cross-origin" allow="accelerometer; encrypted-media; gyroscope; picture-in-picture; fullscreen" allowFullScreen style={{ width: '100%', height: '100%', border: 0, backgroundColor: '#101E1C' }} />;
}
