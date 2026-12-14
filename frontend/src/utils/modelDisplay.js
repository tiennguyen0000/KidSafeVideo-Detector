export const MODEL_TYPE_LABELS = {
    fusion_gated: 'Gated Fusion',
    baseline_image_only: 'Image Only',
    baseline_text_only: 'Text Only',
    baseline_average: 'Average Fusion',
};

export const ENCODER_MODE_LABELS = {
    ultra_light: 'Ultra-Light',
    balanced: 'Balanced',
};

export function getModelTypeLabel(modelType) {
    if (!modelType) return 'Unknown';
    return MODEL_TYPE_LABELS[modelType] || modelType.replaceAll('_', ' ');
}

export function getEncoderModeLabel(mode) {
    if (!mode) return 'Unknown';
    return ENCODER_MODE_LABELS[mode] || mode.replaceAll('_', ' ');
}

export function getVersionLabel(version) {
    if (!version) return '-';
    return version;
}

export function isGatedModel(model) {
    return model?.model_type === 'fusion_gated';
}

/**
 * Image + text + audio models keep model_type fusion_gated; they are recognised by
 * training_config.modalities (or use_audio) and by the "_av_" version prefix.
 */
export function isAudioModel(model) {
    if (!model) return false;
    let config = model.training_config;
    if (typeof config === 'string') {
        try { config = JSON.parse(config); } catch { config = null; }
    }
    if (config?.modalities) return config.modalities.includes('aud');
    if (config?.use_audio !== undefined) return Boolean(config.use_audio);
    return typeof model.version === 'string' && model.version.includes('_av_');
}
