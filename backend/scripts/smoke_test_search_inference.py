"""Regression tests for progressive inference, partial failures and ingestion."""
import asyncio
import importlib
import tempfile
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, Mock, patch

router = importlib.import_module('api.router')
downloader = importlib.import_module('common.data.youtube_downloader')


def video(key):
    return {'id': f'yt_{key}', 'videoUrl': f'https://www.youtube.com/watch?v={key}', 'title': key}


class InferenceContractTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.db = Mock()
        self.db.get_video.return_value = None
        self.db.get_latest_prediction.return_value = None
        self.db.get_inference_job.return_value = None
        self.db.execute.return_value = []
        self.patch = patch.object(router, 'db', self.db)
        self.patch.start()
        self.addCleanup(self.patch.stop)

    async def test_cached_predictions_survive_airflow_enqueue_failure(self):
        self.db.get_video.side_effect = lambda url: {'label': 'Safe'} if url.endswith('cached') else None
        trigger = AsyncMock(return_value={'status': 'failed', 'error': 'Airflow unavailable'})
        with patch.object(router, 'trigger_airflow_dag', trigger):
            result = await router.run_inference_batch(router.InferenceBatchRequest(videos=[video('cached'), video('new')], mode='balanced'))
        self.assertEqual(result['existing_predictions'][0]['video_id'], 'yt_cached')
        self.assertEqual(result['existing_predictions'][0]['prediction'], 'Safe')
        self.assertEqual(result['failed_videos'][0]['video_id'], 'yt_new')
        self.assertEqual(result['queued_videos'], [])
        self.db.upsert_inference_job.assert_any_call(video('new')['videoUrl'], 'balanced', status='error', error=unittest.mock.ANY)

    async def test_download_error_is_visible_before_video_exists(self):
        self.db.get_inference_job.return_value = {'status': 'error', 'error': 'YouTube unavailable'}
        result = await router.get_inference_result('yt_failed', mode='ultra_light')
        self.db.get_inference_job.assert_called_with(video('failed')['videoUrl'], 'ultra_light')
        self.assertEqual(result['status'], 'error')
        self.assertEqual(result['message'], 'YouTube unavailable')
        self.assertEqual(result['stage'], 'ingestion')

    async def test_job_completion_without_prediction_does_not_unlock_playback(self):
        self.db.get_inference_job.return_value = {'status': 'completed', 'error': None}
        result = await router.get_inference_result('yt_pending', mode='balanced')
        self.assertEqual(result['status'], 'processing')
        self.assertNotIn('prediction', result)

    async def test_prediction_cache_wins_over_old_failure_metadata(self):
        self.db.get_latest_prediction.return_value = {'y_pred': 'Safe', 'confidence': .91}
        self.db.get_inference_job.return_value = {'status': 'error', 'error': 'old failure'}
        result = await router.get_inference_result('yt_cached', mode='ultra_light')
        self.assertEqual(result['status'], 'completed')
        self.assertEqual(result['prediction'], 'Safe')

    async def test_pending_ingestion_job_is_created_before_trigger(self):
        async def trigger(*args):
            self.db.upsert_inference_job.assert_called_with(video('new')['videoUrl'], 'balanced', status='pending')
            return {'status': 'triggered', 'response': {'dag_run_id': 'test'}}
        with patch.object(router, 'trigger_airflow_dag', trigger):
            result = await router.run_inference_batch(router.InferenceBatchRequest(videos=[video('new')], mode='balanced'))
        self.assertEqual(result['queued_videos'], ['yt_new'])


class DownloadProgressTests(unittest.TestCase):
    def test_partial_failures_publish_per_video_and_keep_actual_successful_urls(self):
        db = Mock(); storage = Mock()
        storage.object_exists.return_value = False
        storage.upload_file.return_value = True
        with tempfile.TemporaryDirectory() as directory:
            instance = Mock(output_dir=Path(directory), last_error='Không tải được video')
            paths = []
            for key in ['b', 'c']:
                p = Path(directory) / f'{key}.mp4'; p.write_bytes(b'video'); paths.append((key, str(p)))
            instance.download_video.side_effect = [None, *paths]
            with patch.object(downloader, 'YouTubeDownloader', return_value=instance):
                result = downloader.download_and_ingest_videos([video('a'), video('b'), video('c')], db, storage, mode='balanced')
        self.assertEqual(result['failed'], 1)
        self.assertEqual(result['ingested'], 2)
        self.assertEqual(result['ingested_video_urls'], [video('b')['videoUrl'], video('c')['videoUrl']])
        self.assertEqual(result['failed_video_urls'], [video('a')['videoUrl']])
        db.upsert_inference_job.assert_any_call(video('a')['videoUrl'], 'balanced', status='error', error='Không tải được video')
        self.assertEqual(db.upsert_video_for_inference.call_count, 2)

    def test_all_downloads_fail_with_explicit_error_counts(self):
        db = Mock(); storage = Mock()
        with tempfile.TemporaryDirectory() as directory:
            instance = Mock(output_dir=Path(directory), last_error='Unavailable')
            instance.download_video.return_value = None
            with patch.object(downloader, 'YouTubeDownloader', return_value=instance):
                result = downloader.download_and_ingest_videos([video('a'), video('b')], db, storage)
        self.assertEqual(result['failed'], 2)
        self.assertEqual(result['ingested'], 0)
        storage.upload_file.assert_not_called()


if __name__ == '__main__':
    unittest.main(verbosity=2)
