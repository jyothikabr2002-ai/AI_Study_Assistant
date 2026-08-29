/**
 * AI Study Assistant - Frontend JavaScript Logic
 * Multi-Agent Pipeline Control, Student Profile Switcher, Health Diagnostics & Q&A Rendering.
 */

document.addEventListener('DOMContentLoaded', () => {
    // DOM Elements
    const studentSelect = document.getElementById('student-select');
    const studentIdDisplay = document.getElementById('student-id-display');
    const profileName = document.getElementById('profile-name');

    const scenarioPills = document.querySelectorAll('.scenario-pill');
    const qaForm = document.getElementById('qa-form');
    const questionInput = document.getElementById('question-input');
    const askBtn = document.getElementById('ask-btn');

    const dropZone = document.getElementById('drop-zone');
    const fileInput = document.getElementById('file-input');
    const browseBtn = document.getElementById('browse-btn');
    const uploadProgress = document.getElementById('upload-progress');
    const uploadFilename = document.getElementById('upload-filename');
    const uploadPercent = document.getElementById('upload-percent');
    const progressBarFill = document.getElementById('progress-bar-fill');
    const uploadStatusText = document.getElementById('upload-status-text');
    const docList = document.getElementById('doc-list');
    const docCountBadge = document.getElementById('doc-count-badge');
    const emptyDocs = document.getElementById('empty-docs');

    const pipelineBadge = document.getElementById('pipeline-status-badge');
    const agentRowResearch = document.getElementById('agent-row-research');
    const agentRowAnalysis = document.getElementById('agent-row-analysis');
    const agentRowReview = document.getElementById('agent-row-review');

    const badgeResearch = document.getElementById('badge-research');
    const badgeAnalysis = document.getElementById('badge-analysis');
    const badgeReview = document.getElementById('badge-review');

    const welcomeView = document.getElementById('welcome-view');
    const answerSection = document.getElementById('answer-section');
    const reviewStatusBanner = document.getElementById('review-status-banner');
    const bannerIcon = document.getElementById('banner-icon');
    const bannerTitle = document.getElementById('banner-title');
    const bannerSummary = document.getElementById('banner-summary');
    const bannerBadge = document.getElementById('banner-badge');
    const answerText = document.getElementById('answer-text');
    const copyAnswerBtn = document.getElementById('copy-answer-btn');
    const sourcesCount = document.getElementById('sources-count');
    const sourcesContainer = document.getElementById('sources-container');

    const ollamaStatusPill = document.getElementById('ollama-status');
    const pineconeStatusPill = document.getElementById('pinecone-status');

    let currentRawAnswer = '';

    // =========================================================================
    // 1. Initial Health Checks & Document Fetch
    // =========================================================================
    checkSystemHealth();
    fetchDocuments();
    setInterval(checkSystemHealth, 30000);

    async function checkSystemHealth() {
        try {
            const res = await fetch('/health');
            const data = await res.json();

            // Ollama Status
            if (data.ollama && data.ollama.running) {
                const modelName = data.ollama.current_model || 'llama3.2';
                ollamaStatusPill.className = 'status-pill online';
                ollamaStatusPill.innerHTML = `<span class="status-dot"></span><span class="status-text"><i class="fa-solid fa-microchip"></i> Ollama: Online (${modelName})</span>`;
                ollamaStatusPill.title = `Ollama service active with model '${modelName}'.`;
            } else {
                ollamaStatusPill.className = 'status-pill offline';
                ollamaStatusPill.innerHTML = `<span class="status-dot"></span><span class="status-text"><i class="fa-solid fa-triangle-exclamation"></i> Ollama: Offline</span>`;
                ollamaStatusPill.title = data.ollama?.error || "Ollama is not running. Run 'ollama serve' in PowerShell.";
            }

            // Pinecone Status
            if (data.pinecone && data.pinecone.connected) {
                const idx = data.pinecone.index_name || 'study-assistant';
                pineconeStatusPill.className = 'status-pill online';
                pineconeStatusPill.innerHTML = `<span class="status-dot"></span><span class="status-text"><i class="fa-solid fa-database"></i> Pinecone: Connected (${idx})</span>`;
                pineconeStatusPill.title = `Pinecone index '${idx}' connected.`;
            } else {
                pineconeStatusPill.className = 'status-pill offline';
                pineconeStatusPill.innerHTML = `<span class="status-dot"></span><span class="status-text"><i class="fa-solid fa-triangle-exclamation"></i> Pinecone: Not Connected</span>`;
                pineconeStatusPill.title = data.pinecone?.message || 'Check PINECONE_API_KEY in .env';
            }
        } catch (err) {
            console.error('Health check failed:', err);
        }
    }

    // =========================================================================
    // 2. Student Profile Switcher
    // =========================================================================
    const studentProfiles = {
        'STU001': { id: 'STU001', name: 'Alex Chen' },
        'STU002': { id: 'STU002', name: 'Priya Sharma' },
        'STU003': { id: 'STU003', name: 'Rahul Verma' }
    };

    if (studentSelect) {
        studentSelect.addEventListener('change', (e) => {
            const selected = studentProfiles[e.target.value] || studentProfiles['STU001'];
            studentIdDisplay.value = selected.id;
            profileName.textContent = selected.name;
        });
    }

    // =========================================================================
    // 3. Quick Demo Scenarios (1-Click Fill)
    // =========================================================================
    scenarioPills.forEach(pill => {
        pill.addEventListener('click', () => {
            const q = pill.getAttribute('data-question');
            questionInput.value = q;
            questionInput.focus();
        });
    });

    // =========================================================================
    // 4. PDF Upload & Document Management
    // =========================================================================
    browseBtn.addEventListener('click', () => fileInput.click());
    dropZone.addEventListener('click', (e) => {
        if (e.target !== browseBtn && !browseBtn.contains(e.target)) {
            fileInput.click();
        }
    });

    ['dragenter', 'dragover'].forEach(eventName => {
        dropZone.addEventListener(eventName, (e) => {
            e.preventDefault();
            dropZone.classList.add('dragover');
        });
    });

    ['dragleave', 'drop'].forEach(eventName => {
        dropZone.addEventListener(eventName, (e) => {
            e.preventDefault();
            dropZone.classList.remove('dragover');
        });
    });

    dropZone.addEventListener('drop', (e) => {
        const files = e.dataTransfer.files;
        if (files.length > 0) {
            handleFileUpload(files[0]);
        }
    });

    fileInput.addEventListener('change', (e) => {
        if (e.target.files.length > 0) {
            handleFileUpload(e.target.files[0]);
        }
    });

    async function handleFileUpload(file) {
        if (!file.name.toLowerCase().endsWith('.pdf')) {
            showToast('Please select a valid PDF file.', 'error');
            return;
        }

        const formData = new FormData();
        formData.append('file', file);

        uploadProgress.style.display = 'block';
        uploadFilename.textContent = file.name;
        uploadPercent.textContent = '15%';
        progressBarFill.style.width = '15%';
        uploadStatusText.textContent = 'Uploading PDF...';
        browseBtn.disabled = true;

        try {
            setTimeout(() => {
                uploadPercent.textContent = '50%';
                progressBarFill.style.width = '50%';
                uploadStatusText.textContent = 'Extracting pages & chunking text...';
            }, 300);

            setTimeout(() => {
                uploadPercent.textContent = '80%';
                progressBarFill.style.width = '80%';
                uploadStatusText.textContent = 'Generating local embeddings (MiniLM-L6-v2) & indexing in Pinecone...';
            }, 700);

            const res = await fetch('/upload', {
                method: 'POST',
                body: formData
            });

            const data = await res.json();

            if (res.ok && data.success) {
                uploadPercent.textContent = '100%';
                progressBarFill.style.width = '100%';
                uploadStatusText.textContent = 'Complete!';

                showToast(data.message || 'PDF processed and indexed into Pinecone!', 'success');
                setTimeout(() => {
                    uploadProgress.style.display = 'none';
                    progressBarFill.style.width = '0%';
                }, 1200);

                fetchDocuments();
            } else {
                uploadProgress.style.display = 'none';
                showToast(data.error || 'Failed to process PDF.', 'error');
            }
        } catch (err) {
            uploadProgress.style.display = 'none';
            showToast('Upload failed: ' + err.message, 'error');
        } finally {
            browseBtn.disabled = false;
            fileInput.value = '';
        }
    }

    async function fetchDocuments() {
        try {
            const res = await fetch('/documents');
            const data = await res.json();

            if (data.documents && data.documents.length > 0) {
                emptyDocs.style.display = 'none';
                docCountBadge.textContent = `${data.documents.length} File${data.documents.length > 1 ? 's' : ''}`;
                
                docList.innerHTML = '';
                data.documents.forEach(doc => {
                    const item = document.createElement('div');
                    item.className = 'doc-row-item';
                    item.innerHTML = `
                        <div class="doc-row-left">
                            <i class="fa-solid fa-file-pdf doc-row-icon"></i>
                            <div class="doc-row-details">
                                <span class="doc-row-title" title="${doc.document_name}">${doc.document_name}</span>
                                <span class="doc-row-meta">${doc.total_pages} Pages • ${doc.total_chunks} Chunks</span>
                            </div>
                        </div>
                        <button class="doc-del-btn" title="Delete document vectors" data-name="${doc.document_name}">
                            <i class="fa-regular fa-trash-can"></i>
                        </button>
                    `;
                    docList.appendChild(item);
                });

                document.querySelectorAll('.doc-del-btn').forEach(btn => {
                    btn.addEventListener('click', async () => {
                        const docName = btn.getAttribute('data-name');
                        if (confirm(`Remove "${docName}" from index?`)) {
                            await deleteDocument(docName);
                        }
                    });
                });

            } else {
                docList.innerHTML = '';
                docList.appendChild(emptyDocs);
                emptyDocs.style.display = 'block';
                docCountBadge.textContent = '0 Files';
            }
        } catch (err) {
            console.error('Failed to fetch documents:', err);
        }
    }

    async function deleteDocument(docName) {
        try {
            const res = await fetch(`/documents/${encodeURIComponent(docName)}`, {
                method: 'DELETE'
            });
            const data = await res.json();
            if (data.success) {
                showToast(`Removed "${docName}" from Pinecone.`, 'info');
                fetchDocuments();
            } else {
                showToast(data.error || 'Failed to remove document.', 'error');
            }
        } catch (err) {
            showToast('Delete error: ' + err.message, 'error');
        }
    }

    // =========================================================================
    // 5. Multi-Agent Processing Pipeline Execution
    // =========================================================================
    qaForm.addEventListener('submit', async (e) => {
        e.preventDefault();
        const question = questionInput.value.trim();
        if (!question) {
            showToast('Please enter a question.', 'error');
            return;
        }

        // Trigger visual pipeline animation
        startPipelineAnimation();

        try {
            const res = await fetch('/ask', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ question: question })
            });

            const data = await res.json();

            stopPipelineAnimation();

            if (res.ok && data.success) {
                renderAnswerResult(data);
            } else {
                showToast(data.error || 'Failed to execute Multi-Agent pipeline.', 'error');
            }

        } catch (err) {
            stopPipelineAnimation();
            showToast('Request failed: ' + err.message, 'error');
        }
    });

    function startPipelineAnimation() {
        askBtn.disabled = true;
        askBtn.innerHTML = '<i class="fa-solid fa-arrows-spin fa-spin"></i> Multi-Agent Team Active...';
        welcomeView.style.display = 'none';
        answerSection.style.display = 'none';

        // Update Pipeline Header Badge
        pipelineBadge.className = 'pipeline-ready-badge processing';
        pipelineBadge.textContent = 'Processing...';

        // Reset agent statuses
        setAgentState(agentRowResearch, badgeResearch, 'running', 'Searching...');
        setAgentState(agentRowAnalysis, badgeAnalysis, 'idle', 'Idle');
        setAgentState(agentRowReview, badgeReview, 'idle', 'Idle');

        // Visual transition steps
        setTimeout(() => {
            setAgentState(agentRowResearch, badgeResearch, 'completed', 'Completed ✓');
            setAgentState(agentRowAnalysis, badgeAnalysis, 'running', 'Analyzing...');
        }, 1400);

        setTimeout(() => {
            setAgentState(agentRowAnalysis, badgeAnalysis, 'completed', 'Completed ✓');
            setAgentState(agentRowReview, badgeReview, 'running', 'Reviewing...');
        }, 3200);
    }

    function stopPipelineAnimation() {
        askBtn.disabled = false;
        askBtn.innerHTML = '<i class="fa-solid fa-paper-plane"></i> Launch Multi-Agent Team';

        pipelineBadge.className = 'pipeline-ready-badge';
        pipelineBadge.textContent = 'Ready';

        setAgentState(agentRowResearch, badgeResearch, 'completed', 'Completed ✓');
        setAgentState(agentRowAnalysis, badgeAnalysis, 'completed', 'Completed ✓');
        setAgentState(agentRowReview, badgeReview, 'completed', 'Approved ✓');
    }

    function setAgentState(rowElem, badgeElem, state, label) {
        if (state === 'running') {
            rowElem.className = 'agent-timeline-item active';
            badgeElem.className = 'agent-state-pill running';
            badgeElem.textContent = label || 'Running';
        } else if (state === 'completed') {
            rowElem.className = 'agent-timeline-item completed';
            badgeElem.className = 'agent-state-pill completed';
            badgeElem.textContent = label || 'Completed ✓';
        } else {
            rowElem.className = 'agent-timeline-item';
            badgeElem.className = 'agent-state-pill idle';
            badgeElem.textContent = label || 'Idle';
        }
    }

    // =========================================================================
    // 6. Render Final Answer & Verified Sources
    // =========================================================================
    function renderAnswerResult(data) {
        answerSection.style.display = 'flex';
        currentRawAnswer = data.answer || '';

        const status = (data.review_status || 'APPROVED').toUpperCase();

        // 1. Review Status Banner
        if (status === 'NOT_FOUND' || (data.answer && data.answer.toLowerCase().includes('could not be found in the uploaded study material'))) {
            reviewStatusBanner.className = 'status-banner banner-not-found';
            bannerIcon.className = 'fa-solid fa-triangle-exclamation';
            bannerTitle.textContent = 'Review Status: Not Found in Study Materials';
            bannerSummary.textContent = data.review_summary || 'The requested question cannot be answered from the uploaded materials.';
            bannerBadge.className = 'banner-badge-tag not-found';
            bannerBadge.textContent = 'NOT FOUND';
            badgeReview.textContent = 'Not Found ⚠';
        } else if (status === 'REVISED') {
            reviewStatusBanner.className = 'status-banner banner-revised';
            bannerIcon.className = 'fa-solid fa-pen-to-square';
            bannerTitle.textContent = 'Review Status: Revised & Grounded';
            bannerSummary.textContent = data.review_summary || 'Answer was refined by Review Agent to ensure 100% factual support.';
            bannerBadge.className = 'banner-badge-tag revised';
            bannerBadge.textContent = 'REVISED';
            badgeReview.textContent = 'Revised ✓';
        } else {
            reviewStatusBanner.className = 'status-banner banner-approved';
            bannerIcon.className = 'fa-solid fa-circle-check';
            bannerTitle.textContent = 'Review Status: Verified & Approved';
            bannerSummary.textContent = data.review_summary || 'Answer is verified and fully supported by retrieved study material.';
            bannerBadge.className = 'banner-badge-tag approved';
            bannerBadge.textContent = 'APPROVED';
            badgeReview.textContent = 'Approved ✓';
        }

        // 2. Render Markdown
        if (window.marked) {
            answerText.innerHTML = marked.parse(data.answer);
        } else {
            answerText.textContent = data.answer;
        }

        // 3. Render Sources & Citations
        const sources = data.sources || [];
        sourcesCount.textContent = `${sources.length} Citation${sources.length === 1 ? '' : 's'}`;
        sourcesContainer.innerHTML = '';

        if (sources.length === 0) {
            sourcesContainer.innerHTML = '<p style="color: var(--text-dim); font-size: 0.8rem; font-style: italic;">No specific document citations found.</p>';
        } else {
            sources.forEach(src => {
                const card = document.createElement('div');
                card.className = 'source-item-card';
                card.innerHTML = `
                    <div class="source-item-header">
                        <div class="source-item-doc">
                            <i class="fa-solid fa-file-pdf"></i>
                            <span>${escapeHtml(src.document_name)}</span>
                        </div>
                        <div class="source-item-badges">
                            <span class="badge-page">Page ${src.page_number}</span>
                            <span class="badge-score">Match: ${(src.score * 100).toFixed(0)}%</span>
                        </div>
                    </div>
                    <div class="source-item-snippet">"${escapeHtml(src.snippet)}"</div>
                `;
                sourcesContainer.appendChild(card);
            });
        }

        // Smooth scroll
        answerSection.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
    }

    // Copy to clipboard
    copyAnswerBtn.addEventListener('click', () => {
        if (!currentRawAnswer) return;
        navigator.clipboard.writeText(currentRawAnswer).then(() => {
            const orig = copyAnswerBtn.innerHTML;
            copyAnswerBtn.innerHTML = '<i class="fa-solid fa-check"></i> Copied!';
            setTimeout(() => copyAnswerBtn.innerHTML = orig, 2000);
        });
    });

    function showToast(message, type = 'info') {
        const container = document.getElementById('toast-container');
        const toast = document.createElement('div');
        toast.className = `toast ${type}`;
        
        let icon = 'fa-info-circle';
        if (type === 'success') icon = 'fa-circle-check';
        if (type === 'error') icon = 'fa-triangle-exclamation';

        toast.innerHTML = `<i class="fa-solid ${icon}"></i> <span>${escapeHtml(message)}</span>`;
        container.appendChild(toast);

        setTimeout(() => {
            toast.style.opacity = '0';
            toast.style.transform = 'translateY(10px)';
            toast.style.transition = 'all 0.3s ease';
            setTimeout(() => toast.remove(), 300);
        }, 4000);
    }

    function escapeHtml(str) {
        if (!str) return '';
        return str
            .replace(/&/g, "&amp;")
            .replace(/</g, "&lt;")
            .replace(/>/g, "&gt;")
            .replace(/"/g, "&quot;")
            .replace(/'/g, "&#039;");
    }
});
