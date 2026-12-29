import { useState, useEffect, useCallback } from 'react';
import { useIngest } from '../hooks/useIngest';
import { PIPELINES, useTrain } from '../hooks/useTrain';
import MetricsModal from '../components/MetricsModal';
import { getEncoderModeLabel, getModelTypeLabel, getVersionLabel } from '../utils/modelDisplay';
import './TrainingPage.css';

function TrainingPage() {
    // Use custom hooks
    const {
        loading: ingestLoading,
        error: ingestError,
        result: ingestResult,
        status: ingestStatus,
        ingest,
        csvFiles,
        csvFilesLoading,
        loadCsvFiles,
    } = useIngest();

    const {
        pipeline,
        setPipeline,
        mode,
        setMode,
        epochs,
        setEpochs,
        skipPrecomputeIfCached,
        setSkipPrecomputeIfCached,
        pipelineConfig,
        loading: trainLoading,
        error: trainError,
        result: trainResult,
        status: trainStatus,
        startTraining,
        models,
        modelsLoading,
        loadData,
        getFusionConfigByPipeline,
    } = useTrain();

    const [autoTrain, setAutoTrain] = useState(true);
    const [selectedCsv, setSelectedCsv] = useState('labels.csv');
    const [message, setMessage] = useState(null);
    const [selectedModelId, setSelectedModelId] = useState(null);
    const [historyPipeline, setHistoryPipeline] = useState('all');

    // Handle ingest result
    useEffect(() => {
        if (ingestResult) {
            setMessage({
                type: 'success',
                text: ingestResult.message || 'Ingestion triggered successfully!',
            });
        }
    }, [ingestResult]);

    // Handle ingest error
    useEffect(() => {
        if (ingestError) {
            setMessage({
                type: 'error',
                text: ingestError,
            });
        }
    }, [ingestError]);

    // Handle train result
    useEffect(() => {
        if (trainResult) {
            setMessage({
                type: 'success',
                text: trainResult.message || 'Training triggered successfully!',
            });
        }
    }, [trainResult]);

    // Handle train error
    useEffect(() => {
        if (trainError) {
            setMessage({
                type: 'error',
                text: trainError,
            });
        }
    }, [trainError]);

    // Handle ingest click
    const handleIngest = useCallback(async () => {
        setMessage(null);
        const csvPath = selectedCsv !== 'labels.csv' ? selectedCsv : null;
        await ingest(autoTrain, csvPath, mode);
    }, [ingest, autoTrain, selectedCsv, mode]);

    // Handle train click
    const handleTrain = useCallback(async () => {
        setMessage(null);
        await startTraining();
    }, [startTraining]);

    // History has its own filter; selecting a training head must not hide
    // checkpoints from the other heads.
    const encoderModels = models.filter((model) => model.mode === mode);
    const currentModels = encoderModels.filter((model) => (
        historyPipeline === 'all' || model.model_type === PIPELINES[historyPipeline]?.modelType
    ));
    const currentFusionConfig = getFusionConfigByPipeline(pipeline);

    return (
        <div className="training-page">
            {/* Header */}
            <div className="page-header">
                <h1 className="page-title">Ingest & Training</h1>
                <p className="page-subtitle">Upload data và train models phân loại video</p>
            </div>

            {/* Message */}
            {message && (
                <div className={`message message-${message.type}`}>
                    {message.text}
                </div>
            )}

            {/* Main Grid */}
            <div className="training-grid">
                {/* Ingest Section */}
                <div className="card ingest-card">
                    <div className="card-header">
                        <h2 className="card-title">Data Ingestion</h2>
                    </div>

                    <div className="card-body">
                        <p className="card-description">
                            Chọn file CSV từ thư mục <code>data/raw/</code> để ingest vào hệ thống.
                            CSV cần có ít nhất 2 cột: <code>link</code> và <code>category_real</code>.
                        </p>

                        {/* CSV File Selection */}
                        <div className="csv-select-group">
                            <label htmlFor="csv-select">Chọn file CSV:</label>
                            <select
                                id="csv-select"
                                className="select"
                                value={selectedCsv}
                                onChange={(e) => setSelectedCsv(e.target.value)}
                                disabled={csvFilesLoading || ingestLoading}
                            >
                                {csvFilesLoading ? (
                                    <option>Đang tải...</option>
                                ) : csvFiles.length === 0 ? (
                                    <option value="labels.csv">labels.csv (mặc định)</option>
                                ) : (
                                    csvFiles.map((file) => (
                                        <option key={file.name} value={file.name}>
                                            {file.name} ({(file.size / 1024).toFixed(1)} KB)
                                        </option>
                                    ))
                                )}
                            </select>
                            <button
                                className="btn btn-sm btn-secondary"
                                onClick={loadCsvFiles}
                                disabled={csvFilesLoading}
                                title="Refresh danh sách file CSV"
                            >
                                ↻
                            </button>
                        </div>

                        <div className="ingest-options">
                            <label className="checkbox-label">
                                <input
                                    type="checkbox"
                                    checked={autoTrain}
                                    onChange={(e) => setAutoTrain(e.target.checked)}
                                />
                                <span className="checkbox-text">Auto-train sau khi preprocessing xong</span>
                            </label>
                        </div>

                        <button
                            className="btn btn-primary btn-lg"
                            onClick={handleIngest}
                            disabled={ingestLoading}
                        >
                            {ingestLoading ? (
                                ingestStatus === 'uploading' ? 'Đang upload...' : 'Đang xử lý...'
                            ) : (
                                `Trigger Ingestion (${selectedCsv})`
                            )}
                        </button>
                    </div>
                </div>

                {/* Pipeline Section */}
                <div className="card pipeline-card">
                    <div className="card-header">
                        <h2 className="card-title">Training Modes</h2>
                    </div>

                    <div className="card-body">
                        <div className="encoder-mode-selector">
                            <div>
                                <strong>Encoder mode</strong>
                                <p>Chọn cấu hình encoder dùng cho training và auto-train sau ingest.</p>
                            </div>
                            <div className="toggle-group">
                                {['ultra_light', 'balanced'].map((option) => (
                                    <button
                                        key={option}
                                        className={`toggle-option ${mode === option ? 'active' : ''}`}
                                        onClick={() => setMode(option)}
                                    >
                                        {getEncoderModeLabel(option)}
                                    </button>
                                ))}
                            </div>
                        </div>

                        {/* Training Mode Toggle */}
                        <div className="toggle-group pipeline-toggle">
                            {Object.values(PIPELINES).map((option) => (
                                <button
                                    key={option.id}
                                    className={`toggle-option ${pipeline === option.id ? 'active' : ''}`}
                                    onClick={() => setPipeline(option.id)}
                                >
                                    {option.name.replace('Baseline: ', '')}
                                </button>
                            ))}
                        </div>

                        {/* Training Mode Info */}
                        <div className={`pipeline-info pipeline-${pipelineConfig?.tone || 'accent'}`}>
                            <h3>{pipelineConfig?.name}</h3>
                            <div className="pipeline-fusion">
                                <strong>Encoder:</strong> {mode === 'balanced'
                                    ? 'ResNet50 + Vietnamese SimCSE/PhoBERT'
                                    : 'EfficientNet-B0 + multilingual MiniLM'}
                            </div>
                            <div className="pipeline-models">
                                <strong>Models:</strong>
                                <ul>
                                    {pipelineConfig?.models.map((model, idx) => (
                                        <li key={idx}>{model}</li>
                                    ))}
                                </ul>
                            </div>
                            <div className="pipeline-fusion">
                                <strong>Fusion:</strong> {pipelineConfig?.fusion}
                            </div>
                            <p style={{ marginTop: '8px', fontSize: '0.8rem', color: 'var(--text-muted)' }}>
                                {pipelineConfig?.description}
                            </p>
                        </div>

                        {/* Epochs Input */}
                        <div className="epochs-input">
                            <label htmlFor="epochs">Epochs:</label>
                            <input
                                type="number"
                                id="epochs"
                                className="input"
                                value={epochs}
                                onChange={(e) => setEpochs(Math.max(1, parseInt(e.target.value) || 1))}
                                min="1"
                                max="100"
                                style={{ width: '100px', marginLeft: '8px' }}
                            />
                        </div>

                        <div className="training-options">
                            <div className="spark-backend-note">
                                <strong>Spark backend bắt buộc</strong>
                                <span>Spark phân phối bước chuẩn bị embedding; fusion head được tối ưu trên driver.</span>
                            </div>

                            <label className="checkbox-label">
                                <input
                                    type="checkbox"
                                    checked={skipPrecomputeIfCached}
                                    onChange={(e) => setSkipPrecomputeIfCached(e.target.checked)}
                                />
                                <span className="checkbox-text">Skip precompute nếu embedding cache đã có sẵn</span>
                            </label>
                        </div>

                        <button
                            className="btn btn-primary btn-lg"
                            onClick={handleTrain}
                            disabled={trainLoading || trainStatus === 'training'}
                        >
                            {trainStatus === 'training' ? 'Training...' : 'Start Training'}
                        </button>
                    </div>
                </div>
            </div>

            {/* Model History */}
            <div className="card models-card">
                <div className="card-header">
                    <h2 className="card-title">Model History ({getEncoderModeLabel(mode)})</h2>
                    <button className="btn btn-secondary" onClick={loadData} disabled={modelsLoading}>
                        {modelsLoading ? 'Loading...' : 'Refresh'}
                    </button>
                </div>

                <div className="card-body">
                    <div className="history-filters">
                        <label htmlFor="history-pipeline">Model:</label>
                        <select
                            id="history-pipeline"
                            className="select"
                            value={historyPipeline}
                            onChange={(event) => setHistoryPipeline(event.target.value)}
                        >
                            <option value="all">Tất cả model ({encoderModels.length})</option>
                            {Object.values(PIPELINES).map((option) => (
                                <option key={option.id} value={option.id}>
                                    {option.name} ({encoderModels.filter((model) => model.model_type === option.modelType).length})
                                </option>
                            ))}
                        </select>
                        <span>{currentModels.length} / {encoderModels.length} model</span>
                    </div>
                    {currentModels.length === 0 ? (
                        <div className="empty-models">
                            <p>Chưa có model nào khớp bộ lọc lịch sử.</p>
                        </div>
                    ) : (
                        <div className="models-table-wrapper">
                            <table className="models-table">
                                <thead>
                                    <tr>
                                        <th>Training Mode</th>
                                        <th>Encoder Config</th>
                                        <th>Version</th>
                                        <th>Status</th>
                                        <th>Accuracy</th>
                                        <th>Created</th>
                                        <th>Actions</th>
                                    </tr>
                                </thead>
                                <tbody>
                                    {currentModels.map((model) => (
                                        <tr key={model.id}>
                                            <td>{getModelTypeLabel(model.model_type)}</td>
                                            <td>{getEncoderModeLabel(model.mode)}</td>
                                            <td>{getVersionLabel(model.version)}</td>
                                            <td>
                                                {model.is_active ? (
                                                    <span className="status-active">Active</span>
                                                ) : (
                                                    <span className="status-inactive">Inactive</span>
                                                )}
                                            </td>
                                            <td>
                                                <span className="metrics">
                                                    {model.metrics?.accuracy
                                                        ? `${(model.metrics.accuracy * 100).toFixed(1)}%`
                                                        : '-'}
                                                </span>
                                            </td>
                                            <td>
                                                {model.created_at
                                                    ? new Date(model.created_at).toLocaleDateString('vi-VN')
                                                    : '-'}
                                            </td>
                                            <td>
                                                <button
                                                    className="btn btn-sm btn-secondary"
                                                    onClick={() => setSelectedModelId(model.id)}
                                                    title="View detailed metrics"
                                                >
                                                    View Metrics
                                                </button>
                                            </td>
                                        </tr>
                                    ))}
                                </tbody>
                            </table>
                        </div>
                    )}
                </div>
            </div>

            {/* Fusion Config */}
            {Object.keys(currentFusionConfig).length > 0 && (
                <div className="card fusion-card">
                    <div className="card-header">
                        <h2 className="card-title">Fusion Weights</h2>
                    </div>

                    <div className="card-body">
                        <div className="fusion-grid">
                            {Object.entries(currentFusionConfig).map(([className, weights]) => (
                                <div key={className} className="fusion-mode">
                                    <h4>{className}</h4>
                                    <pre>
                                        Text: {weights.w_text?.toFixed(2) || '0.50'}{'\n'}
                                        Image: {weights.w_img?.toFixed(2) || '0.50'}
                                    </pre>
                                </div>
                            ))}
                        </div>
                    </div>
                </div>
            )}

            {/* Metrics Modal */}
            {selectedModelId && (
                <MetricsModal
                    modelId={selectedModelId}
                    onClose={() => setSelectedModelId(null)}
                />
            )}
        </div>
    );
}

export default TrainingPage;
