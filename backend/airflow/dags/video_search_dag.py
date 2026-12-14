"""
Video Search DAG
Search videos from YouTube and cache results
"""
from datetime import datetime, timedelta
from airflow import DAG
from airflow.operators.python import PythonOperator

default_args = {
    "owner": "video_classifier",
    "depends_on_past": False,
    "retries": 1,
    "retry_delay": timedelta(minutes=1),
}


def search_videos(**context):
    """Search videos from YouTube only."""
    from common.pipelines.youtube_service import YouTubeService
    from common.io import queue
    import logging
    
    logger = logging.getLogger(__name__)
    
    conf = context["dag_run"].conf or {}
    keyword = conf.get("keyword", "")
    try:
        requested_results = int(conf.get("max_results", 24))
    except (TypeError, ValueError):
        requested_results = 24
    target_total = max(1, requested_results)
    safe_search = conf.get("safe_search", "none")
    if safe_search not in ("none", "moderate", "strict"):
        safe_search = "none"
    # "Load more": {"video": <token>|None, "short": <token>|None} from the previous page.
    # A type whose token is missing is exhausted and is not searched again.
    page_tokens = conf.get("page_tokens")
    is_continuation = isinstance(page_tokens, dict)
    page_tokens = page_tokens if is_continuation else {}
    next_page_tokens = {"video": None, "short": None}
    dag_run_id = context["dag_run"].run_id
    
    if not keyword:
        logger.warning("No keyword provided for video search")
        return {"status": "error", "error": "No keyword provided"}
    
    all_videos = []
    
    # =========================================================================
    # Search YouTube only.
    # Keep a balanced mix of regular videos and shorts while respecting
    # the requested total count from the API/frontend.
    # =========================================================================
    regular_target = max(1, target_total - (target_total // 2))
    short_target = max(0, target_total - regular_target)

    logger.info(
        f"Searching YouTube for: {keyword} (target_total={target_total}, "
        f"regular_target={regular_target}, short_target={short_target}, safe_search={safe_search})"
    )
    try:
        youtube = YouTubeService()

        # 1) Search regular videos
        youtube_videos = []
        if not is_continuation or page_tokens.get("video"):
            youtube_videos = youtube.search_videos(
                keyword=keyword,
                video_type="video",
                max_results=regular_target,
                safe_search=safe_search,
                page_token=page_tokens.get("video"),
            )
            next_page_tokens["video"] = youtube.last_next_page_token

        # 2) Search Shorts
        youtube_shorts = []
        if short_target > 0 and (not is_continuation or page_tokens.get("short")):
            youtube_shorts = youtube.search_videos(
                keyword=keyword,
                video_type="short",
                max_results=short_target,
                safe_search=safe_search,
                page_token=page_tokens.get("short"),
            )
            next_page_tokens["short"] = youtube.last_next_page_token

        # Add platform info + merge + dedup
        merged = {}
        for v in (youtube_videos + youtube_shorts):
            v["source"] = "youtube"
            vid = v.get("video_id") or v.get("id") or v.get("videoId")
            if vid:
                merged[vid] = v
            else:
                merged[id(v)] = v  # fallback

        all_videos.extend(list(merged.values()))
        logger.info(f"  YouTube: found {len(merged)} videos (videos={len(youtube_videos)}, shorts={len(youtube_shorts)})")

    except Exception as e:
        logger.error(f"  YouTube search error: {e}")

    
    # =========================================================================
    # Limit to the requested total (random sampling if exceeds)
    # =========================================================================
    logger.info(f"Total: {len(all_videos)} videos from YouTube (before limit)")
    
    if len(all_videos) > target_total:
        import random
        random.shuffle(all_videos)  # Shuffle for random selection
        all_videos = all_videos[:target_total]
        logger.info(f"Limited to {target_total} videos (randomly selected)")
    
    # Cache results in database (cross-container via PostgreSQL).
    # Page tokens go in a companion row so the videos row keeps its list format.
    queue.cache_search_results(f"{dag_run_id}::meta", {"next_page_tokens": next_page_tokens})
    queue.cache_search_results(dag_run_id, all_videos)
    
    youtube_count = len([v for v in all_videos if v.get("source") == "youtube"])
    
    logger.info(f"Final result: {len(all_videos)} videos (YouTube: {youtube_count})")
    
    return {
        "status": "completed", 
        "count": len(all_videos), 
        "source": "youtube",
        "youtube_count": youtube_count,
    }


with DAG(
    dag_id="video_search",
    default_args=default_args,
    description="Search videos from YouTube",
    schedule_interval=None,  # Triggered manually via API
    start_date=datetime(2024, 1, 1),
    catchup=False,
    tags=["video", "search", "youtube"],
    max_active_runs=5,
) as dag:
    
    search_task = PythonOperator(
        task_id="search_videos",
        python_callable=search_videos,
        provide_context=True,
    )
