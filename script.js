const dropZone = document.getElementById('drop-zone');
const fileInput = document.getElementById('file-input');
const uploadSection = document.querySelector('.upload-section');
const loader = document.getElementById('loader');
const resultSection = document.getElementById('result-section');

// Event Listeners for Drag and Drop
dropZone.addEventListener('click', () => fileInput.click());

dropZone.addEventListener('dragover', (e) => {
    e.preventDefault();
    dropZone.classList.add('dragover');
});

dropZone.addEventListener('dragleave', () => {
    dropZone.classList.remove('dragover');
});

dropZone.addEventListener('drop', (e) => {
    e.preventDefault();
    dropZone.classList.remove('dragover');
    if (e.dataTransfer.files.length) {
        fileInput.files = e.dataTransfer.files;
        handleUpload(fileInput.files[0]);
    }
});

fileInput.addEventListener('change', () => {
    if (fileInput.files.length) {
        handleUpload(fileInput.files[0]);
    }
});

function handleUpload(file) {
    // UI Transitions
    uploadSection.style.display = 'none';
    loader.style.display = 'block';
    
    // Cycle Steps
    const steps = document.querySelectorAll('.step');
    let stepIndex = 0;
    const interval = setInterval(() => {
        steps.forEach(s => s.classList.remove('active'));
        if(stepIndex < steps.length) {
            steps[stepIndex].classList.add('active');
            stepIndex++;
        }
    }, 800);

    // Prepare form data
    const formData = new FormData();
    formData.append('file', file);

    // API Call
    fetch('/predict', {
        method: 'POST',
        body: formData
    })
    .then(response => response.json())
    .then(data => {
        clearInterval(interval);
        if(data.error) {
            alert("Error analyzing image: " + data.error);
            resetApp();
            return;
        }
        displayResults(data);
    })
    .catch(err => {
        clearInterval(interval);
        console.error(err);
        alert("Fatal error during analysis.");
        resetApp();
    });
}

function displayResults(data) {
    loader.style.display = 'none';
    resultSection.style.display = 'block';

    // Populate images/videos
    const previewImg = document.getElementById('preview-img');
    const previewVid = document.getElementById('preview-video');
    const fileExt = data.image_url.split('.').pop().toLowerCase();
    
    if (['mp4', 'avi', 'mov', 'webm'].includes(fileExt)) {
        previewImg.style.display = 'none';
        previewVid.style.display = 'block';
        previewVid.src = data.image_url;
    } else {
        previewVid.style.display = 'none';
        previewImg.style.display = 'block';
        previewImg.src = data.image_url;
    }
    
    document.getElementById('heatmap-img').src = data.heatmap_url;

    // Status Badge
    const resultBadge = document.getElementById('final-result');
    resultBadge.textContent = data.result;
    
    if(!data.is_fake) {
        resultBadge.classList.add('real');
        document.querySelector('.progress-bar-fill').style.background = 'linear-gradient(90deg, #ff3366, #00ff88)';
    } else {
        resultBadge.classList.remove('real');
        document.querySelector('.progress-bar-fill').style.background = 'linear-gradient(90deg, #00ff88, #ff3366)';
    }

    // Trust Score Animation
    document.getElementById('trust-percentage').textContent = data.trust_score + '%';
    
    // Slight delay to allow CSS transition
    setTimeout(() => {
        document.getElementById('trust-bar').style.width = data.trust_score + '%';
    }, 100);

    // Multi-model details
    document.getElementById('resnet-conf').textContent = data.confidence_resnet + '% FAKE';
    document.getElementById('effnet-conf').textContent = data.confidence_efficientnet + '% FAKE';

    // Forensic Rendering
    const forensicList = document.getElementById('forensic-list');
    forensicList.innerHTML = '';
    if(data.forensics) {
        for(const [metric, scoreStr] of Object.entries(data.forensics)) {
            const row = document.createElement('div');
            row.className = 'model-row';
            row.innerHTML = `<span>${metric}:</span><span class="badge" style="background: rgba(255,165,0,0.1); color: #fff;">${scoreStr}</span>`;
            forensicList.appendChild(row);
        }
    }
}

function resetApp() {
    fileInput.value = '';
    resultSection.style.display = 'none';
    loader.style.display = 'none';
    uploadSection.style.display = 'block';
    
    // Stop video if it was playing
    const previewVid = document.getElementById('preview-video');
    if (previewVid) {
        previewVid.pause();
        previewVid.src = "";
    }
    
    // Reset bar
    document.getElementById('trust-bar').style.width = '0%';
}


