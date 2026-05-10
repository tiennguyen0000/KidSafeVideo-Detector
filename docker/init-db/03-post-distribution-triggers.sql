-- ============================================================================
-- POST-DISTRIBUTION TRIGGERS
-- ============================================================================
-- Run AFTER tables are distributed. Triggers on distributed tables must be
-- added after create_distributed_table() calls.
-- ============================================================================

-- Create triggers for updated_at timestamp updates
CREATE TRIGGER update_videos_meta_timestamp BEFORE UPDATE ON videos_meta
    FOR EACH ROW EXECUTE FUNCTION update_updated_at_column();

CREATE TRIGGER update_videos_content_timestamp BEFORE UPDATE ON videos_content
    FOR EACH ROW EXECUTE FUNCTION update_updated_at_column();

CREATE TRIGGER update_video_preprocess_timestamp BEFORE UPDATE ON video_preprocess
    FOR EACH ROW EXECUTE FUNCTION update_updated_at_column();

CREATE TRIGGER update_training_samples_v2_timestamp BEFORE UPDATE ON training_samples_v2
    FOR EACH ROW EXECUTE FUNCTION update_updated_at_column();

-- ============================================================================
-- VERIFICATION
-- ============================================================================

SELECT 'Triggers created successfully' as status;
SELECT 
    trigger_name,
    event_object_table
FROM information_schema.triggers
WHERE trigger_schema = 'public'
ORDER BY event_object_table, trigger_name;
