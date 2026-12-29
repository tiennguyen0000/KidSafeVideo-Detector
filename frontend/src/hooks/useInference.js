import { useState, useCallback, useEffect, useRef } from "react";
import {
  searchVideos,
  getSearchResults,
  runInference,
  runBatchInference,
  getPrediction,
} from "../api";

const SEARCH_POLL_INTERVAL_MS = 2000;
const INFERENCE_POLL_INTERVAL_MS = 5000;

function getDefaultInferenceMode() {
  if (typeof window === "undefined") {
    return "ultra_light";
  }

  const storedMode = window.localStorage.getItem("defaultInferenceMode");
  if (storedMode === "ultra_light" || storedMode === "balanced") {
    return storedMode;
  }
  return "ultra_light";
}

/**
 * Get consistent video ID from video object
 * Handles both YouTube (with id field) and TikTok (with videoId/video_id field)
 */
function getVideoId(video) {
  return video.id || video.videoId || video.video_id || video.videoUrl || "";
}

function buildInferenceResult(result) {
  return {
    prediction: result.prediction,
    confidence: result.confidence,
    source: result.source || "inference",
    is_harmful: result.prediction !== "Safe",
  };
}

function getErrorMessage(error, fallbackMessage) {
  return error instanceof Error ? error.message : fallbackMessage;
}

/**
 * Custom hook for inference logic
 * Manages video search, inference status, and results
 */
export function useInference() {
  const [videos, setVideos] = useState([]);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState(null);
  const [inferenceStatus, setInferenceStatus] = useState({}); // { videoId: { status, result } }
  const timerRefs = useRef({
    searchInterval: null,
    inferenceInterval: null,
  });

  const clearTimer = useCallback((key) => {
    if (timerRefs.current[key]) {
      clearTimeout(timerRefs.current[key]);
      timerRefs.current[key] = null;
    }
  }, []);

  const clearSearchTimers = useCallback(() => {
    clearTimer("searchInterval");
  }, [clearTimer]);

  const clearInferenceTimers = useCallback(() => {
    clearTimer("inferenceInterval");
  }, [clearTimer]);

  const setVideoInferenceState = useCallback((videoId, status, result = null, errorMessage = null) => {
    setInferenceStatus((prev) => ({
      ...prev,
      [videoId]: { status, result, error: errorMessage },
    }));
  }, []);

  useEffect(() => {
    return () => {
      clearSearchTimers();
      clearInferenceTimers();
    };
  }, [clearSearchTimers, clearInferenceTimers]);

  /**
   * Poll for inference results for queued videos.
   */
  const pollQueuedVideos = useCallback(
    (queuedVideoIds, mode) => {
      clearInferenceTimers();
      const pendingVideoIds = new Set(queuedVideoIds);

      timerRefs.current.inferenceInterval = setInterval(async () => {
        const videoChecks = await Promise.all(
          [...pendingVideoIds].map(async (videoId) => {
            try {
              const result = await getPrediction(videoId, mode);
              return { videoId, result };
            } catch (requestError) {
              return { videoId, requestError };
            }
          }),
        );

        for (const { videoId, result, requestError } of videoChecks) {
          if (requestError) {
            continue;
          }

          if (result.status === "completed") {
            pendingVideoIds.delete(videoId);
            setVideoInferenceState(videoId, "done", buildInferenceResult(result));
            continue;
          }

          if (result.status === "error") {
            pendingVideoIds.delete(videoId);
            setVideoInferenceState(videoId, "error", null, result.message || "Inference failed");
            continue;
          }
        }

        if (pendingVideoIds.size === 0) {
          clearInferenceTimers();
        }
      }, INFERENCE_POLL_INTERVAL_MS);
    },
    [clearInferenceTimers, setVideoInferenceState],
  );

  /**
   * Run batch inference for all videos
   * This uses the new batch endpoint that:
   * - Returns cached predictions immediately for existing videos
   * - Triggers download + preprocessing + inference for new videos
   */
  const runBatchInferenceForVideos = useCallback(
    async (videoList, mode = getDefaultInferenceMode()) => {
      const initialStatus = {};
      videoList.forEach((video) => {
        const videoId = getVideoId(video);
        initialStatus[videoId] = { status: "loading", result: null, error: null };
      });
      setInferenceStatus(initialStatus);
      clearInferenceTimers();

      try {
        const response = await runBatchInference(videoList, mode);

        if (response.existing_predictions) {
          response.existing_predictions.forEach((pred) => {
            setVideoInferenceState(pred.video_id, "done", buildInferenceResult(pred));
          });
        }

        for (const failed of response.failed_videos || []) {
          setVideoInferenceState(failed.video_id, "error", null, failed.message || "Không xử lý được video");
        }

        if (response.queued_videos && response.queued_videos.length > 0) {
          pollQueuedVideos(response.queued_videos, mode);
        }
      } catch (requestError) {
        const message = getErrorMessage(requestError, "Batch inference failed");
        videoList.forEach((video) => {
          const videoId = getVideoId(video);
          setVideoInferenceState(videoId, "error", null, message);
        });
      }
    },
    [clearInferenceTimers, pollQueuedVideos, setVideoInferenceState],
  );

  /**
   * Search for videos
   */
  const search = useCallback(
    async (keyword, videoType = "regular", mode = getDefaultInferenceMode()) => {
      if (!keyword.trim()) return;

      clearSearchTimers();
      clearInferenceTimers();
      setLoading(true);
      setError(null);
      setInferenceStatus({});
      setVideos([]);

      try {
        const response = await searchVideos(keyword, videoType);

        if (response.status === "error") {
          throw new Error(response.message || "Search failed");
        }

        const dagRunId = response.dag_run_id;
        timerRefs.current.searchInterval = setInterval(async () => {
          try {
            const result = await getSearchResults(dagRunId);

            if (result.status === "completed" && result.videos) {
              clearSearchTimers();
              setVideos(result.videos);
              setLoading(false);
              runBatchInferenceForVideos(result.videos, mode);
              return;
            }

            if (result.status === "error") {
              clearSearchTimers();
              setError(result.error || "Search failed");
              setLoading(false);
            }
          } catch (requestError) {
            clearSearchTimers();
            setError(getErrorMessage(requestError, "Search failed"));
            setLoading(false);
          }
        }, SEARCH_POLL_INTERVAL_MS);

      } catch (requestError) {
        setError(getErrorMessage(requestError, "Search failed"));
        setVideos([]);
        setLoading(false);
      }
    },
    [clearInferenceTimers, clearSearchTimers, runBatchInferenceForVideos],
  );

  /**
   * Run inference for a single video
   */
  const runInferenceForVideo = useCallback(
    async (videoId, mode = getDefaultInferenceMode()) => {
      setInferenceStatus((prev) => ({
        ...prev,
        [videoId]: { status: "loading", result: null },
      }));

      try {
        const result = await runInference(videoId, mode);
        if (result.status === "completed") {
          setVideoInferenceState(videoId, "done", buildInferenceResult(result));
          return;
        }

        if (result.status === "error") {
          setVideoInferenceState(
            videoId,
            "error",
            null,
            result.message || "Inference failed",
          );
          return;
        }

        pollQueuedVideos([videoId], mode);
      } catch (requestError) {
        setVideoInferenceState(
          videoId,
          "error",
          null,
          getErrorMessage(requestError, "Inference failed"),
        );
      }
    },
    [pollQueuedVideos, setVideoInferenceState],
  );

  /**
   * Get inference result for a video
   */
  const getInferenceResult = useCallback(
    (videoId) => {
      return inferenceStatus[videoId] || { status: "pending", result: null };
    },
    [inferenceStatus],
  );

  /**
   * Check if a video is safe
   */
  const isVideoSafe = useCallback(
    (videoId) => {
      const inference = inferenceStatus[videoId];
      return inference?.status === "done" && !inference?.result?.is_harmful;
    },
    [inferenceStatus],
  );

  /**
   * Check if inference is done for a video
   */
  const isInferenceDone = useCallback(
    (videoId) => {
      const inference = inferenceStatus[videoId];
      return inference?.status === "done" || inference?.status === "error";
    },
    [inferenceStatus],
  );

  return {
    videos,
    loading,
    error,
    search,
    runInferenceForVideo,
    getInferenceResult,
    isVideoSafe,
    isInferenceDone,
  };
}

export default useInference;
