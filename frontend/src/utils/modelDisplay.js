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
