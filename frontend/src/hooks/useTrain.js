import { useState, useEffect, useCallback, useRef } from 'react';
import { triggerTraining, getTrainingJob, listModels, getFusionConfig } from '../api';
import { isAudioModel } from '../utils/modelDisplay';

/**
 * Pipeline configurations
 */
export const PIPELINES = {
    gated: {
        id: 'gated',
        name: 'Gated Fusion',
        mode: 'ultra_light',
        fusionType: 'gated',
        modelType: 'fusion_gated',
        models: ['EfficientNet-B0', 'SentenceBERT Tiny'],
        fusion: 'GMU (Gated Multimodal Unit)',
        description: 'Mô hình đa phương thức chính trong báo cáo, học trọng số giữa ảnh và transcript',
        tone: 'success',
        useAudio: false,
    },
    gatedAudio: {
        id: 'gatedAudio',
        name: 'Gated Fusion + Audio',
        mode: 'ultra_light',
        fusionType: 'gated',
        modelType: 'fusion_gated',
        models: ['EfficientNet-B0', 'SentenceBERT Tiny', 'PANNs CNN14 (audio)'],
        fusion: 'GMU 3 nhánh (ảnh + transcript + âm thanh)',
        description: 'Thêm nhánh âm thanh (tiếng động, nhạc nền) vào gated fusion. Chỉ hỗ trợ Ultra-Light',
        tone: 'success',
        useAudio: true,
        onlyModes: ['ultra_light'],
    },
    imageOnly: {
        id: 'imageOnly',
        name: 'Baseline: Image Only',
        mode: 'ultra_light',
        fusionType: 'image_only',
        modelType: 'baseline_image_only',
        models: ['EfficientNet-B0'],
        fusion: 'Image-only classifier',
        description: 'Baseline chỉ dùng frame để so sánh với fusion đa phương thức',
        tone: 'baseline',
    },
    textOnly: {
        id: 'textOnly',
        name: 'Baseline: Text Only',
        mode: 'ultra_light',
        fusionType: 'text_only',
        modelType: 'baseline_text_only',
        models: ['SentenceBERT Tiny'],
        fusion: 'Text-only classifier',
        description: 'Baseline chỉ dùng transcript để đo đóng góp của nhánh văn bản',
        tone: 'baseline',
    },
    averageFusion: {
        id: 'averageFusion',
        name: 'Baseline: Average Fusion',
        mode: 'ultra_light',
        fusionType: 'average',
        modelType: 'baseline_average',
        models: ['EfficientNet-B0', 'SentenceBERT Tiny'],
        fusion: 'Fixed 50/50 Average Fusion',
        description: 'Baseline fusion cố định để so sánh với gated fusion học được trọng số',
        tone: 'baseline',
    },
};

/**
 * Custom hook for training functionality
 * Handles pipeline selection, training trigger, model history
 */
export function useTrain() {
    const [pipeline, setPipeline] = useState('gated');
    const [mode, setMode] = useState('ultra_light');
    const [epochs, setEpochs] = useState(20);
    const [skipPrecomputeIfCached, setSkipPrecomputeIfCached] = useState(true);
    const [loading, setLoading] = useState(false);
    const [error, setError] = useState(null);
    const [result, setResult] = useState(null);
    const [status, setStatus] = useState('idle'); // idle, training, done, error

    // Model history
    const [models, setModels] = useState([]);
    const [modelsLoading, setModelsLoading] = useState(false);

    // Fusion config
    const [fusionConfig, setFusionConfig] = useState({});
    const trainingPollRef = useRef(null);

    useEffect(() => () => {
        if (trainingPollRef.current) clearInterval(trainingPollRef.current);
    }, []);

    /**
     * Load models and fusion config
     */
    const loadData = useCallback(async () => {
        setModelsLoading(true);
        try {
            const [modelsRes, fusionRes] = await Promise.all([
                listModels().catch(() => ({ models: [] })),
                getFusionConfig().catch(() => ({})),
            ]);
            setModels(modelsRes.models || []);
            setFusionConfig(fusionRes || {});
        } finally {
            setModelsLoading(false);
        }
    }, []);

    // Load on mount
    useEffect(() => {
        loadData();
    }, [loadData]);

    /**
     * Start training with current pipeline settings
     */
    const startTraining = useCallback(async () => {
        const pipelineConfig = PIPELINES[pipeline];
        if (!pipelineConfig) {
            setError('Invalid pipeline selected');
            return;
        }
        if (pipelineConfig.onlyModes && !pipelineConfig.onlyModes.includes(mode)) {
            setError(`${pipelineConfig.name} chỉ hỗ trợ mode: ${pipelineConfig.onlyModes.join(', ')}`);
            setStatus('error');
            return;
        }

        setLoading(true);
        setError(null);
        setStatus('training');

        try {
            const response = await triggerTraining(
                mode,
                epochs,
                pipelineConfig.fusionType,
                {
                    skipPrecomputeIfCached,
                    useAudio: Boolean(pipelineConfig.useAudio),
                },
            );
            setResult(response);
            setStatus('training');

            trainingPollRef.current = setInterval(async () => {
                try {
                    const job = await getTrainingJob(response.job_id);
                    setResult(job);
                    if (job.status === 'completed') {
                        clearInterval(trainingPollRef.current);
                        trainingPollRef.current = null;
                        setStatus('done');
                        setLoading(false);
                        await loadData();
                    } else if (job.status === 'error') {
                        clearInterval(trainingPollRef.current);
                        trainingPollRef.current = null;
                        setStatus('error');
                        setError(job.error || 'Training failed');
                        setLoading(false);
                    }
                } catch (pollError) {
                    setError(pollError.message);
                }
            }, 5000);

            return response;
        } catch (err) {
            setError(err.message);
            setStatus('error');
            throw err;
        } finally {
            if (!trainingPollRef.current) {
                setLoading(false);
            }
        }
    }, [
        pipeline,
        mode,
        epochs,
        skipPrecomputeIfCached,
        loadData,
    ]);

    /**
     * Get models for a specific pipeline
     */
    const getModelsByPipeline = useCallback((pipelineId) => {
        const pipelineConfig = PIPELINES[pipelineId];
        if (!pipelineConfig) return [];
        return models.filter((model) => (
            model.mode === mode &&
            (!pipelineConfig.modelType || model.model_type === pipelineConfig.modelType) &&
            // Gated and Gated + Audio share model_type fusion_gated; split them by modalities.
            (pipelineConfig.useAudio === undefined || isAudioModel(model) === pipelineConfig.useAudio)
        ));
    }, [models, mode]);

    /**
     * Get active model for a pipeline
     */
    const getActiveModel = useCallback((pipelineId, modelType) => {
        const pipelineModels = getModelsByPipeline(pipelineId);
        return pipelineModels.find(m => m.model_type === modelType && m.is_active);
    }, [getModelsByPipeline]);

    /**
     * Get fusion config for a pipeline
     */
    const getFusionConfigByPipeline = useCallback(() => {
        return fusionConfig[mode] || {};
    }, [fusionConfig, mode]);

    /**
     * Reset training state
     */
    const reset = useCallback(() => {
        setLoading(false);
        setError(null);
        setResult(null);
        setStatus('idle');
    }, []);

    return {
        // Pipeline settings
        pipeline,
        setPipeline,
        mode,
        setMode,
        epochs,
        setEpochs,
        skipPrecomputeIfCached,
        setSkipPrecomputeIfCached,
        pipelineConfig: PIPELINES[pipeline],

        // Training state
        loading,
        error,
        result,
        status,
        startTraining,
        reset,

        // Models
        models,
        modelsLoading,
        loadData,
        getModelsByPipeline,
        getActiveModel,

        // Fusion config
        fusionConfig,
        getFusionConfigByPipeline,
    };
}

export default useTrain;
