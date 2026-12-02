
const API_URL = "http://127.0.0.1:8000/predict";
const MODEL_PERFORMANCE_URL = "http://127.0.0.1:8000/model-performance";
const STORAGE_KEY = "flowknow_cycle_records";

let cycleRecords = JSON.parse(localStorage.getItem(STORAGE_KEY)) || [];
let symptomRecords = cycleRecords;
let cycleChart;


// ================= SAVE DATA =================

function saveRecords() {
    localStorage.setItem(STORAGE_KEY, JSON.stringify(cycleRecords));
}


// ================= MODEL PERFORMANCE =================

async function loadModelPerformance() {
    const status = document.getElementById("modelPerformanceStatus");
    const metricsContainer = document.getElementById("modelMetrics");

    try {
        const response = await fetch(MODEL_PERFORMANCE_URL);
        if (!response.ok) {
            throw new Error("Model performance request failed");
        }

        const result = await response.json();
        const metrics = result.metrics;

        if (result.status !== "available" || !metrics) {
            metricsContainer.hidden = true;
            status.textContent = result.message ||
                "Model performance metrics have not been evaluated yet.";
            return;
        }

        const formatPercent = value =>
            Number.isFinite(Number(value))
                ? `${(Number(value) * 100).toFixed(2)}%`
                : "--";

        document.getElementById("modelAccuracy").textContent =
            formatPercent(metrics.accuracy);
        document.getElementById("modelPrecision").textContent =
            formatPercent(metrics.precision);
        document.getElementById("modelRecall").textContent =
            formatPercent(metrics.recall);
        document.getElementById("modelF1").textContent =
            formatPercent(metrics.f1_score);

        metricsContainer.hidden = false;
        status.textContent = `Macro averages on ${result.test_samples} held-out test examples.`;
    } catch (error) {
        console.error("Model performance error:", error);
        metricsContainer.hidden = true;
        status.textContent =
            "Model performance metrics are currently unavailable. Check that the FastAPI backend is running.";
    }
}


// ================= NAVIGATION =================

function showPage(pageId) {

    document.querySelectorAll(".page").forEach(page => {
        page.classList.remove("active");
    });

    document.querySelectorAll(".nav").forEach(nav => {
        nav.classList.remove("active");
    });

    const page = document.getElementById(pageId);

    if (page) {
        page.classList.add("active");
    }

    const navButton = document.querySelector(
        `.nav[data-page="${pageId}"]`
    );

    if (navButton) {
        navButton.classList.add("active");
    }

    window.scrollTo({
        top: 0,
        behavior: "smooth"
    });
}


document.querySelectorAll(".nav").forEach(button => {
    button.addEventListener("click", () => {
        showPage(button.dataset.page);
    });
});


document.querySelectorAll("[data-goto]").forEach(button => {
    button.addEventListener("click", () => {
        showPage(button.dataset.goto);
    });
});


// ================= MODAL =================

const modal = document.getElementById("cycleModal");

const openButtons = [
    document.getElementById("openAddCycle"),
    document.getElementById("openAddCycleHistory")
];


function openCycleModal() {
    modal.classList.add("show");
    document.body.style.overflow = "hidden";
}


function closeCycleModal() {
    modal.classList.remove("show");
    document.body.style.overflow = "";
}


openButtons.forEach(button => {
    if (button) {
        button.addEventListener("click", openCycleModal);
    }
});


document.getElementById("closeModal")
    .addEventListener("click", closeCycleModal);


document.getElementById("cancelCycle")
    .addEventListener("click", closeCycleModal);


modal.addEventListener("click", function(event) {
    if (event.target === modal) {
        closeCycleModal();
    }
});


document.addEventListener("keydown", function(event) {
    if (event.key === "Escape") {
        closeCycleModal();
    }
});


// ================= AUTOMATIC CALCULATIONS =================

const startDateInput = document.getElementById("startDate");
const endDateInput = document.getElementById("endDate");
const cycleLengthInput = document.getElementById("cycleLength");
const periodDurationInput = document.getElementById("periodDuration");


function calculateDates() {

    const startDate = startDateInput.value;
    const endDate = endDateInput.value;


    // Calculate period duration

    if (startDate && endDate) {

        const start = new Date(startDate + "T00:00:00");
        const end = new Date(endDate + "T00:00:00");

        const difference = Math.round(
            (end - start) / (1000 * 60 * 60 * 24)
        );

        const duration = difference + 1;

        if (difference >= 0) {
            periodDurationInput.value = duration;
        } else {
            periodDurationInput.value = "";
        }

    } else {
        periodDurationInput.value = "";
    }


    // Calculate cycle length from previous cycle

    if (startDate) {

        const currentStart = new Date(startDate + "T00:00:00");

        const previousRecords = cycleRecords
            .filter(record => record.startDate)
            .sort((a, b) =>
                new Date(b.startDate) - new Date(a.startDate)
            );


        if (previousRecords.length > 0) {

            const previousStart = new Date(
                previousRecords[0].startDate + "T00:00:00"
            );

            const difference = Math.round(
                (currentStart - previousStart) /
                (1000 * 60 * 60 * 24)
            );

            cycleLengthInput.value =
                difference > 0 ? difference : "";

        } else {
            cycleLengthInput.value = "";
        }

    } else {
        cycleLengthInput.value = "";
    }

}


startDateInput.addEventListener("change", calculateDates);
endDateInput.addEventListener("change", calculateDates);


// ================= CHART =================

function initializeChart() {

    const canvas = document.getElementById("cycleChart");

    if (!canvas) return;

    cycleChart = new Chart(canvas, {

        type: "line",

        data: {
            labels: [],

            datasets: [{
                label: "Cycle Length",

                data: [],

                borderColor: "#c65d91",

                backgroundColor: "rgba(198, 93, 145, 0.15)",

                fill: true,

                tension: 0.35,

                borderWidth: 3,

                pointRadius: 5,

                pointHoverRadius: 7,

                pointBackgroundColor: "#c65d91",

                pointBorderColor: "#ffffff",

                pointBorderWidth: 2
            }]
        },

        options: {

            responsive: true,

            maintainAspectRatio: false,

            animation: {
                duration: 700
            },

            plugins: {
                legend: {
                    display: true,
                    position: "top"
                },

                tooltip: {
                    callbacks: {
                        label: function(context) {
                            return `Cycle Length: ${context.parsed.y} days`;
                        }
                    }
                }
            },

            scales: {

                y: {
                    min: 15,
                    max: 50,

                    title: {
                        display: true,
                        text: "Cycle Length (Days)"
                    }
                },

                x: {
                    title: {
                        display: true,
                        text: "Cycle Records"
                    }
                }
            }
        }
    });

}


// ================= UPDATE CHART =================

function updateChart() {

    if (!cycleChart) return;

    const validRecords = [...cycleRecords]
        .filter(record => record.length !== null)
        .sort((a, b) =>
            new Date(a.startDate) - new Date(b.startDate)
        );


    cycleChart.data.labels = validRecords.map(record => {

        return new Date(record.startDate + "T00:00:00")
            .toLocaleDateString("en-GB", {
                day: "numeric",
                month: "short",
                year: "numeric"
            });

    });


    cycleChart.data.datasets[0].data =
        validRecords.map(record => record.length);


    // Ensure the line connects multiple records

    cycleChart.data.datasets[0].showLine = true;

    cycleChart.data.datasets[0].fill = true;

    cycleChart.update();

}


// ================= DASHBOARD STATISTICS =================

function updateDashboardStats() {

    const lengths = cycleRecords
        .map(record => record.length)
        .filter(length => length !== null);


    const total = cycleRecords.length;


    document.getElementById("totalCycles").textContent = total;

    document.getElementById("reportTotal").textContent = total;


    if (lengths.length === 0) {

        document.getElementById("avgCycle").textContent = "--";

        document.getElementById("cycleVariation").textContent = "--";

        document.getElementById("reportAverage").textContent = "--";

        document.getElementById("reportShortest").textContent = "--";

        document.getElementById("reportLongest").textContent = "--";

        document.getElementById("aiStatus").textContent = "Pending";

        return;
    }


    const average =
        lengths.reduce((sum, value) => sum + value, 0) /
        lengths.length;


    const shortest = Math.min(...lengths);

    const longest = Math.max(...lengths);

    const variation = longest - shortest;


    document.getElementById("avgCycle").textContent =
        average.toFixed(1) + " days";


    document.getElementById("cycleVariation").textContent =
        variation + " days";


    document.getElementById("reportAverage").textContent =
        average.toFixed(1) + " days";


    document.getElementById("reportShortest").textContent =
        shortest + " days";


    document.getElementById("reportLongest").textContent =
        longest + " days";


    document.getElementById("aiStatus").textContent =
        total >= 3 ? "Ready" : "Pending";

}


// ================= HISTORY =================

function displayHistory() {

    const historyContainer =
        document.getElementById("historyList");

    const dashboardContainer =
        document.getElementById("dashboardHistory");


    if (cycleRecords.length === 0) {

        const emptyHTML = `
            <div class="empty-state">
                <div class="empty-flower">🌸</div>
                <h3>No cycle records yet</h3>
                <p>
                    Start tracking your menstrual cycle by clicking Add Cycle.
                </p>
            </div>
        `;

        historyContainer.innerHTML = emptyHTML;
        dashboardContainer.innerHTML = emptyHTML;

        return;
    }


    const sortedRecords = [...cycleRecords].sort(
        (a, b) => new Date(b.startDate) - new Date(a.startDate)
    );


    const historyHTML = sortedRecords.map(record => {

        const symptomsList = Object.entries(record.symptoms)
            .filter(([name, value]) => value)
            .map(([name]) => name)
            .join(", ");


        const symptomsText =
            symptomsList || "No symptoms recorded";


        const cycleText = record.length !== null
            ? `${record.length} days`
            : "First recorded cycle";


        return `
            <div class="history-row">

                <div class="history-date">
                    <h3>${record.date}</h3>

                    <p>
                        Period: ${record.startDate} – ${record.endDate}
                    </p>
                </div>

                <div class="history-details">

                    <p>
                        <strong>Cycle length:</strong>
                        ${cycleText}
                    </p>

                    <p>
                        <strong>Period duration:</strong>
                        ${record.duration} days
                    </p>

                    <p>
                        <strong>Flow:</strong>
                        ${record.flow}
                    </p>

                    <p>
                        <strong>Stress:</strong>
                        ${record.stress}
                    </p>

                    <p>
                        <strong>Symptoms:</strong>
                        ${symptomsText}
                    </p>

                </div>

                <button
                    class="delete-button"
                    onclick="deleteCycle(${record.id})"
                >
                    Delete
                </button>

            </div>
        `;

    }).join("");


    historyContainer.innerHTML = historyHTML;

    dashboardContainer.innerHTML = historyHTML;

}


// ================= DELETE =================

function deleteCycle(id) {

    const confirmed = confirm(
        "Are you sure you want to delete this cycle?"
    );

    if (!confirmed) return;


    cycleRecords = cycleRecords.filter(
        record => record.id !== id
    );

    symptomRecords = cycleRecords;


    saveRecords();

    displayHistory();

    updateChart();

    updateDashboardStats();

    updateReports();

}


// ================= REPORTS =================

function updateReports() {

    const lengths = cycleRecords
        .map(record => record.length)
        .filter(length => length !== null);


    if (cycleRecords.length === 0) {

        document.getElementById("cycleSummary").textContent =
            "Your cycle summary will appear here.";

        updateSymptomFrequency();

        return;
    }


    if (lengths.length === 0) {

        document.getElementById("cycleSummary").textContent =
            `You have recorded ${cycleRecords.length} cycle(s). ` +
            `Cycle length will be calculated when another cycle is recorded.`;

        updateSymptomFrequency();

        return;
    }


    const average =
        lengths.reduce((sum, value) => sum + value, 0) /
        lengths.length;


    const shortest = Math.min(...lengths);

    const longest = Math.max(...lengths);


    document.getElementById("cycleSummary").textContent =

        `You have recorded ${cycleRecords.length} cycle(s). ` +

        `The average cycle length is ${average.toFixed(1)} days, ` +

        `with recorded lengths ranging from ${shortest} to ${longest} days.`;


    updateSymptomFrequency();

}


// ================= SYMPTOM FREQUENCY =================

function updateSymptomFrequency() {

    const containers = document.querySelectorAll("#symptomFrequency");

    const symptomCounts = {};


    cycleRecords.forEach(record => {

        Object.entries(record.symptoms || {}).forEach(
            ([symptom, present]) => {

                if (present) {
                    symptomCounts[symptom] =
                        (symptomCounts[symptom] || 0) + 1;
                }

            }
        );

    });


    let html = "";


    if (Object.keys(symptomCounts).length === 0) {

        html = `<p class="empty-message">No symptoms recorded yet.</p>`;

    } else {

        html = Object.entries(symptomCounts).map(
            ([symptom, count]) => `
                <div class="frequency-row">
                    <strong>${symptom}</strong>
                    <span>${count} record(s)</span>
                </div>
            `
        ).join("");

    }


    containers.forEach(container => {
        container.innerHTML = html;
    });

}


// ================= FORM =================

document.getElementById("cycleForm")
.addEventListener("submit", async function(event) {

    event.preventDefault();


    const startDate = startDateInput.value;

    const endDate = endDateInput.value;


    if (!startDate || !endDate) {
        alert("Please select both start and end dates.");
        return;
    }


    if (new Date(endDate) < new Date(startDate)) {
        alert("Period end date cannot be before start date.");
        return;
    }


    const duration = Number(periodDurationInput.value);

    const cycleLength = cycleLengthInput.value
        ? Number(cycleLengthInput.value)
        : null;


    const flowLevel =
        document.getElementById("flowLevel").value;


    const stressLevel =
        document.getElementById("stressLevel").value;


    const symptoms = {

        Acne: document.getElementById("acne").checked,

        Fatigue: document.getElementById("fatigue").checked,

        "Mood Changes":
            document.getElementById("moodChanges").checked,

        "Weight Changes":
            document.getElementById("weightChange").checked,

        "Hair Changes":
            document.getElementById("hairChanges").checked,

        Cramps:
            document.getElementById("pain").checked

    };


    const formattedDate = new Date(startDate + "T00:00:00")
        .toLocaleDateString("en-GB", {
            day: "numeric",
            month: "short",
            year: "numeric"
        });


    const newRecord = {

        id: Date.now(),

        date: formattedDate,

        startDate: startDate,

        endDate: endDate,

        length: cycleLength,

        duration: duration,

        flow: flowLevel,

        stress: stressLevel,

        symptoms: symptoms

    };


    cycleRecords.push(newRecord);

    symptomRecords = cycleRecords;


    // SAVE PERMANENTLY IN BROWSER

    saveRecords();


    // Update interface

    displayHistory();

    updateChart();

    updateDashboardStats();

    updateReports();


    // Close modal

    closeCycleModal();


    // Reset form

    this.reset();

    cycleLengthInput.value = "";

    periodDurationInput.value = "";


    // Dashboard

    showPage("dashboard");


    // AI Prediction

    await requestPrediction(newRecord);

});


// ================= AI PREDICTION =================

async function requestPrediction(record) {

    const predictionBox =
        document.getElementById("predictionResult");


    predictionBox.innerHTML = `
        <p>🌸 Preparing your AI analysis...</p>
    `;


    try {

        const response = await fetch(API_URL, {

            method: "POST",

            headers: {
                "Content-Type": "application/json"
            },

            body: JSON.stringify({

                cycle_length: record.length || 28,

                period_duration: record.duration,

                acne: record.symptoms.Acne ? 1 : 0,

                fatigue: record.symptoms.Fatigue ? 1 : 0,

                mood_changes: record.symptoms["Mood Changes"] ? 1 : 0,

                weight_changes: record.symptoms["Weight Changes"] ? 1 : 0,

                hair_changes: record.symptoms["Hair Changes"] ? 1 : 0,

                cramps: record.symptoms.Cramps ? 1 : 0,

                stress_level: Number(record.stress)

            })

        });


        if (!response.ok) {
            throw new Error("API request failed");
        }


        const result = await response.json();

        displayPrediction(result);


    } catch (error) {

        console.error("Prediction error:", error);


        predictionBox.innerHTML = `
            <p>AI prediction is currently unavailable.</p>
            <p>Please check whether your FastAPI backend is running.</p>
        `;

    }

}


// ================= DISPLAY PREDICTION =================

function displayPrediction(result) {

    const predictionBox =
        document.getElementById("predictionResult");

    const fullPrediction =
        document.getElementById("fullPrediction");


    const prediction =

        result.predicted_pattern ||

        result.predicted_class ||

        result.prediction ||

        result.class_name ||

        "Prediction";


    const probabilities =

        result.probabilities ||

        result.probability_scores ||

        result.confidence ||

        {};


    let scoreHTML = "";


    Object.entries(probabilities).forEach(
        ([label, value]) => {

            let score = Number(value);


            if (score <= 1) {
                score = score * 100;
            }


            scoreHTML += `
                <div class="probability-row">
                    <span>${label}</span>
                    <strong>${score.toFixed(2)}%</strong>
                </div>
            `;

        }
    );


    const predictionHTML = `
        <div class="prediction-result">

            <p>
                <strong>Predicted Pattern:</strong>
                ${prediction}
            </p>

            <h4>Probability Scores</h4>

            ${scoreHTML}

            <p class="medical-note">
                Research demonstration using synthetic data.
                This is not a medical diagnosis.
            </p>

        </div>
    `;


    predictionBox.innerHTML = predictionHTML;

    fullPrediction.innerHTML = predictionHTML;


    document.getElementById("aiStatus").textContent = "Complete";


    document.getElementById("explanation").textContent =
        "The prediction is generated from your recorded cycle length, period duration, symptoms and stress level.";


    document.getElementById("symptomInsight").textContent =
        "Symptom patterns are explored using the recorded symptoms across cycles.";

}


// ================= CLEAR ALL DATA =================

function clearAllRecords() {

    const confirmed = confirm(
        "Are you sure you want to delete ALL cycle records? This cannot be undone."
    );

    if (!confirmed) return;


    cycleRecords = [];

    symptomRecords = [];


    localStorage.removeItem(STORAGE_KEY);


    displayHistory();

    updateChart();

    updateDashboardStats();

    updateReports();


    document.getElementById("predictionResult").innerHTML =
        `<p>Add cycle records to begin your AI analysis.</p>`;

    document.getElementById("fullPrediction").innerHTML =
        `<p>Add a cycle record to generate a prediction.</p>`;

    document.getElementById("explanation").textContent =
        "Your explanation will appear after recording data.";

    document.getElementById("symptomInsight").textContent = "";

    alert("All cycle records have been deleted.");
}


// ================= INITIALIZE =================

initializeChart();

loadModelPerformance();

displayHistory();

updateDashboardStats();

updateReports();

updateChart();
