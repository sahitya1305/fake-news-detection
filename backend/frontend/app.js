document.addEventListener('DOMContentLoaded', () => {

    const analyzeBtn = document.getElementById('analyzeBtn');
    const newsInput = document.getElementById('newsInput');

    const loading = document.getElementById('loading');

    const resultSection = document.getElementById('resultSection');

    const predictionText = document.getElementById('predictionText');

    const confidenceValue = document.getElementById('confidenceValue');

    const confidenceBar = document.getElementById('confidenceBar');

    const resultIcon = document.getElementById('resultIcon');

    /* ANALYZE BUTTON */

    analyzeBtn.addEventListener('click', async () => {

        const text = newsInput.value.trim();

        if (text.length < 10) {

            alert('Please enter at least 10 characters.');

            return;
        }

        /* LOADING UI */

        resultSection.classList.add('hidden');

        loading.classList.remove('hidden');

        analyzeBtn.disabled = true;

        analyzeBtn.innerHTML =
            '<i class="fas fa-spinner fa-spin"></i> Analyzing...';

        try {
            const isLocalDevFrontendOnly = window.location.protocol === 'file:' || 
                                           window.location.port === '5500' || 
                                           window.location.port === '3000';
            const apiBase = isLocalDevFrontendOnly ? 'http://127.0.0.1:8000' : '';

            const response = await fetch(`${apiBase}/predict`, {
                method: 'POST',
                headers: {
                    'Content-Type': 'application/json'
                },
                body: JSON.stringify({
                    text: text
                })
            });

            if (!response.ok) {
                let errorMessage = 'Prediction request failed';
                try {
                    const errorData = await response.json();
                    errorMessage = errorData.detail || errorData.message || errorMessage;
                } catch (e) {
                    errorMessage = `Error ${response.status}: ${response.statusText}`;
                }
                throw new Error(errorMessage);
            }

            const data = await response.json();

            /* SHOW RESULT */

            loading.classList.add('hidden');

            resultSection.classList.remove('hidden');

            const isFake =
                data.prediction === 'FAKE NEWS';

            /* RESULT TEXT */

            predictionText.innerHTML = isFake

                ? '<i class="fas fa-triangle-exclamation"></i> FAKE NEWS DETECTED'

                : '<i class="fas fa-circle-check"></i> VERIFIED REAL NEWS';

            predictionText.className =
                isFake ? 'fake-news' : 'real-news';

            /* RESULT ICON */

            resultIcon.innerHTML = isFake

                ? '<i class="fas fa-triangle-exclamation"></i>'

                : '<i class="fas fa-shield-check"></i>';

            resultIcon.className =
                isFake
                ? 'result-icon fake-icon'
                : 'result-icon real-icon';

            /* CONFIDENCE */

            confidenceValue.textContent =
                data.confidence.toFixed(1) + '%';

            confidenceBar.style.width = '0%';

            confidenceBar.className =
                'meter-fill ' +
                (isFake ? 'fill-fake' : 'fill-real');

            setTimeout(() => {

                confidenceBar.style.width =
                    data.confidence + '%';

            }, 200);

        }

        catch (error) {

            console.error(error);

            loading.classList.add('hidden');

            // Distinguish network connection issue from custom backend errors
            if (error.message.includes('Failed to fetch') || error.message.includes('NetworkError') || error.message.includes('network')) {
                alert('Error connecting to backend. Make sure FastAPI is running.');
            } else {
                alert(`Backend Error: ${error.message}`);
            }
        }

        finally {

            analyzeBtn.disabled = false;

            analyzeBtn.innerHTML =
                '<i class="fas fa-search"></i> Analyze Article';
        }

    });

    /* SCROLL ANIMATIONS */

    const cards = document.querySelectorAll(

        '.feature-card, .performance-card, .stat-card'

    );

    function revealCards() {

        cards.forEach(card => {

            const top =
                card.getBoundingClientRect().top;

            if (top < window.innerHeight - 100) {

                card.style.opacity = '1';

                card.style.transform =
                    'translateY(0)';
            }

        });

    }

    revealCards();

    window.addEventListener('scroll', revealCards);

});