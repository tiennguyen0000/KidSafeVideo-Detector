-- Videos found through the kid web (/web) with YouTube safe search on.
-- Pool for the "Video gợi ý cho bé" section: only these, once classified Safe, are recommended.
-- Admin searches (safe search off, often harmful keywords) never enter this pool.
-- Small coordinator-local table; it is never joined with distributed tables.

CREATE TABLE IF NOT EXISTS kid_web_videos (
    video_url TEXT PRIMARY KEY,
    title TEXT,
    keyword TEXT,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

CREATE INDEX IF NOT EXISTS idx_kid_web_videos_created_at ON kid_web_videos(created_at);
