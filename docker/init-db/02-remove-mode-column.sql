-- Migration: Remove mode column from samples
-- This makes samples reusable across ultra_light and balanced modes

-- Drop the mode column and its index
ALTER TABLE samples DROP COLUMN IF EXISTS mode;
DROP INDEX IF EXISTS idx_samples_mode;

-- Note: Existing samples remain valid as they were identical regardless of mode
