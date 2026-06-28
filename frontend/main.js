const uploadBox = document.getElementById("uploadBox");
const imageInput = document.getElementById("imageInput");
const uploadContent = document.getElementById("uploadContent");
const previewImage = document.getElementById("previewImage");
const verifyBtn = document.getElementById("verifyBtn");

const loader = document.getElementById("loader");
const resultBox = document.getElementById("resultBox");
const resultLabel = document.getElementById("resultLabel");
const predictionText = document.getElementById("predictionText");
const confidenceText = document.getElementById("confidenceText");
const confidenceBar = document.getElementById("confidenceBar");
const catProb = document.getElementById("catProb");
const dogProb = document.getElementById("dogProb");

let selectedFile = null;

uploadBox.addEventListener("click", () => {
    imageInput.click();
});

imageInput.addEventListener("change", (event) => {
    const file = event.target.files[0];
    handleFile(file);
});

uploadBox.addEventListener("dragover", (event) => {
    event.preventDefault();
    uploadBox.classList.add("drag-over");
});

uploadBox.addEventListener("dragleave", () => {
    uploadBox.classList.remove("drag-over");
});

uploadBox.addEventListener("drop", (event) => {
    event.preventDefault();
    uploadBox.classList.remove("drag-over");

    const file = event.dataTransfer.files[0];
    handleFile(file);
});

function handleFile(file) {
    if (!file) return;

    if (!file.type.startsWith("image/")) {
        alert("Please upload a valid image file.");
        return;
    }

    selectedFile = file;

    const reader = new FileReader();

    reader.onload = function (event) {
        previewImage.src = event.target.result;
        previewImage.classList.remove("hidden");
        uploadContent.classList.add("hidden");
        verifyBtn.disabled = false;
        resultBox.classList.add("hidden");
    };

    reader.readAsDataURL(file);
}

verifyBtn.addEventListener("click", async () => {
    if (!selectedFile) {
        alert("Please upload an image first.");
        return;
    }

    const formData = new FormData();
    formData.append("image", selectedFile);

    loader.classList.remove("hidden");
    resultBox.classList.add("hidden");
    verifyBtn.disabled = true;
    verifyBtn.textContent = "Checking...";

    try {
        const response = await fetch("/predict", {
            method: "POST",
            body: formData
        });

        const data = await response.json();

        if (!data.success) {
            throw new Error(data.error || "Prediction failed.");
        }

        showResult(data);

    } catch (error) {
        alert("Error: " + error.message);
    } finally {
        loader.classList.add("hidden");
        verifyBtn.disabled = false;
        verifyBtn.textContent = "Verify Image";
    }
});

function showResult(data) {
    const prediction = data.prediction;
    const confidence = data.confidence;

    predictionText.textContent = prediction;
    confidenceText.textContent = `${confidence}%`;
    confidenceBar.style.width = `${confidence}%`;

    catProb.textContent = `${data.cat_probability}%`;
    dogProb.textContent = `${data.dog_probability}%`;

    if (prediction === "Cat") {
        resultLabel.textContent = "Verified Cat";
    } else if (prediction === "Dog") {
        resultLabel.textContent = "Verified Dog";
    } else {
        resultLabel.textContent = "Unknown Image";
    }

    resultBox.classList.remove("hidden");
}