/**
 * app.js — Main Application Controller & Flask API Integration Layer
 *
 * API Contract (when connected to the Python Flask backend):
 *   POST /api/analyze
 *   Content-Type: multipart/form-data (field name: "image")
 *
 * Expected JSON response:
 *   {
 *     "status": "success",
 *     "predicted_class": "genuine" | "potentially_manipulated",
 *     "confidence": 0.0 - 1.0,
 *     "model_name": "...",
 *     "model_version": "...",
 *     "disclaimer": "..."
 *   }
 *
 * IMPORTANT:
 * - Mock mode is DISABLED by default (devMockMode = false).
 * - If the backend is not connected, a clear "Backend not connected" error is shown.
 * - Real mode NEVER falls back to fake or sample predictions.
 */

(function () {
  "use strict";

  var CONFIG = Object.freeze({
    API_ENDPOINT: "/api/analyze",
    API_FIELD_NAME: "image",
    REQUEST_TIMEOUT_MS: 30000,
    MOCK_DELAY_MS: 850
  });

  var appState = {
    isAnalysing: false,
    devMockMode: false // Strictly OFF by default
  };

  var elements = {};

  function updateAnalyseButtonState() {
    var hasFile = Boolean(window.UploadModule.getSelectedFile());

    if (appState.isAnalysing) {
      elements.analyseButton.disabled = true;
      elements.analyseButton.classList.remove("is-awaiting-file");
      elements.analyseButton.setAttribute("aria-disabled", "true");
      elements.analyseButtonLabel.textContent = "Analysing...";
      return;
    }

    elements.analyseButton.disabled = false;
    if (hasFile) {
      elements.analyseButton.classList.remove("is-awaiting-file");
      elements.analyseButton.setAttribute("aria-disabled", "false");
    } else {
      elements.analyseButton.classList.add("is-awaiting-file");
      elements.analyseButton.setAttribute("aria-disabled", "true");
    }
    elements.analyseButtonLabel.textContent = "Analyse Image";
  }

  function updateMockModeUI() {
    var enabled = appState.devMockMode;
    elements.demoBanner.hidden = !enabled;
    elements.mockModeToggle.checked = enabled;

    if (enabled) {
      elements.modeStatusDot.classList.add("is-mock");
      elements.modeStatusText.innerHTML =
        "Dev mock mode active &middot; UI testing only (no real AI predictions)";
    } else {
      elements.modeStatusDot.classList.remove("is-mock");
      elements.modeStatusText.innerHTML =
        "Live API mode &middot; Sends requests to <code>POST /api/analyze</code>";
    }
  }

  function setMockMode(enabled) {
    appState.devMockMode = Boolean(enabled);
    updateMockModeUI();
  }

  /**
   * Call the real Flask backend API (POST /api/analyze).
   */
  function sendToBackendApi(file) {
    var formData = new FormData();
    formData.append(CONFIG.API_FIELD_NAME, file, file.name);

    var controller = new AbortController();
    var timeoutId = setTimeout(function () {
      controller.abort();
    }, CONFIG.REQUEST_TIMEOUT_MS);

    return fetch(CONFIG.API_ENDPOINT, {
      method: "POST",
      body: formData,
      headers: {
        Accept: "application/json"
      },
      signal: controller.signal
    })
      .then(function (response) {
        clearTimeout(timeoutId);

        var contentType = (response.headers.get("content-type") || "").toLowerCase();
        var isJson = contentType.indexOf("application/json") !== -1;

        if (!isJson) {
          // Static dev servers (e.g., python -m http.server) return HTML 404/405/501 for POST requests.
          if (
            response.status === 404 ||
            response.status === 405 ||
            response.status === 501
          ) {
            throw {
              title: "Backend not connected",
              message:
                "The Flask backend API (POST /api/analyze) is not running or unreachable at this address.",
              detail:
                "Start the Flask backend server to run real AI predictions. No sample prediction was substituted."
            };
          }
          if (response.status === 413) {
            throw {
              title: "File exceeds 5 MB limit",
              message: "The server rejected this upload because the image is larger than 5 MB."
            };
          }
          throw {
            title: "Analysis failed",
            message: "The server returned an unexpected response (HTTP " + response.status + ").",
            detail: "Expected a JSON response from POST /api/analyze."
          };
        }

        return response.json().then(function (data) {
          if (!response.ok || (data && data.status === "error")) {
            var serverMessage =
              (data && (data.message || data.error)) ||
              "The server could not complete image analysis.";
            var errorCode = String((data && data.error_code) || "").toLowerCase();

            if (
              response.status === 503 ||
              errorCode === "model_unavailable" ||
              errorCode === "model_not_available" ||
              serverMessage.toLowerCase().indexOf("model") !== -1 &&
                serverMessage.toLowerCase().indexOf("unavailable") !== -1
            ) {
              throw {
                title: "Model unavailable",
                message: "The detection model is currently unavailable on the server.",
                detail: serverMessage
              };
            }
            if (response.status === 413) {
              throw {
                title: "File exceeds 5 MB limit",
                message: serverMessage
              };
            }
            if (response.status === 415) {
              throw {
                title: "Unsupported file format",
                message: serverMessage
              };
            }
            if (response.status === 400) {
              throw {
                title: "Invalid image upload",
                message: serverMessage
              };
            }
            throw {
              title: "Analysis failed",
              message: serverMessage
            };
          }

          return data;
        });
      })
      .catch(function (error) {
        clearTimeout(timeoutId);

        // Pass through already-structured errors
        if (error && error.title && error.message) {
          throw error;
        }

        if (error && error.name === "AbortError") {
          throw {
            title: "Request timed out",
            message:
              "Analysis took longer than " +
              CONFIG.REQUEST_TIMEOUT_MS / 1000 +
              " seconds and was cancelled. Please try again."
          };
        }

        throw {
          title: "Backend not connected",
          message:
            "Unable to reach the Flask backend API (POST /api/analyze). Please make sure the server is running.",
          detail:
            "This frontend never displays fake AI predictions when the backend is disconnected."
        };
      });
  }

  /**
   * Explicitly opt-in development-only mock simulator (for UI state testing ONLY).
   * Never called unless the user manually enables the dev mock mode toggle.
   */
  function runDevMockScenario(scenario) {
    return new Promise(function (resolve, reject) {
      setTimeout(function () {
        if (scenario === "error_backend") {
          reject({
            title: "Backend not connected",
            message:
              "Simulated UI test: Unable to reach the Flask backend API (POST /api/analyze).",
            detail: "Start the Flask backend server to run real AI predictions."
          });
          return;
        }
        if (scenario === "error_model") {
          reject({
            title: "Model unavailable",
            message:
              "Simulated UI test: The trained detection model is currently unavailable on the server."
          });
          return;
        }
        if (scenario === "error_analysis") {
          reject({
            title: "Analysis failed",
            message:
              "Simulated UI test: An error occurred while analysing the uploaded image."
          });
          return;
        }
        if (scenario === "error_timeout") {
          reject({
            title: "Request timed out",
            message:
              "Simulated UI test: Analysis took too long and was cancelled. Please try again."
          });
          return;
        }

        if (scenario === "genuine") {
          resolve({
            status: "success",
            predicted_class: "genuine",
            confidence: 0.912,
            model_name: "UI-Test-Mock (Not Real)",
            model_version: "dev-mock",
            disclaimer:
              "DEMO DATA ONLY — Mock mode is enabled for UI testing. This is not a real AI prediction."
          });
          return;
        }

        if (scenario === "uncertain") {
          resolve({
            status: "success",
            predicted_class: "potentially_manipulated",
            confidence: 0.584,
            model_name: "UI-Test-Mock (Not Real)",
            model_version: "dev-mock",
            disclaimer:
              "DEMO DATA ONLY — Mock mode is enabled for UI testing. This is not a real AI prediction."
          });
          return;
        }

        // Default mock preview outcome: potentially_manipulated
        resolve({
          status: "success",
          predicted_class: "potentially_manipulated",
          confidence: 0.945,
          model_name: "UI-Test-Mock (Not Real)",
          model_version: "dev-mock",
          disclaimer:
            "DEMO DATA ONLY — Mock mode is enabled for UI testing. This is not a real AI prediction."
        });
      }, CONFIG.MOCK_DELAY_MS);
    });
  }

  function handleAnalyseClick() {
    if (appState.isAnalysing) return;

    var selectedFile = window.UploadModule.getSelectedFile();
    if (!selectedFile) {
      var msg = "Please select an image first.";
      window.UploadModule.showInlineError(msg);
      window.ResultsModule.showError({
        title: "No image selected",
        message: msg,
        detail: "Choose or drag and drop a JPG, JPEG, or PNG image (maximum 5 MB) to begin.",
        canRetry: false
      });
      return;
    }

    window.UploadModule.clearInlineError();
    appState.isAnalysing = true;
    window.UploadModule.setLocked(true);
    updateAnalyseButtonState();

    var isMock = appState.devMockMode;
    window.ResultsModule.showLoading(
      isMock
        ? "Running UI test simulation (dev mock mode — no real AI model)..."
        : "Sending image to POST /api/analyze for inspection."
    );

    var requestPromise = isMock
      ? runDevMockScenario(elements.mockScenarioSelect.value)
      : sendToBackendApi(selectedFile);

    requestPromise
      .then(function (data) {
        window.ResultsModule.showResult(
          data,
          {
            name: selectedFile.name,
            previewUrl: window.UploadModule.getPreviewUrl()
          },
          { isMock: isMock }
        );
      })
      .catch(function (error) {
        window.ResultsModule.showError({
          title: (error && error.title) || "Analysis failed",
          message:
            (error && error.message) ||
            "Unable to analyse this image right now. Please try again.",
          detail: error && error.detail ? error.detail : "",
          canRetry: true
        });
      })
      .finally(function () {
        appState.isAnalysing = false;
        window.UploadModule.setLocked(false);
        updateAnalyseButtonState();
      });
  }

  function resetWorkflow(openPicker) {
    window.UploadModule.removeFile();
    window.ResultsModule.showEmpty();
    updateAnalyseButtonState();
    if (openPicker) {
      window.UploadModule.openFileDialog();
    } else {
      var dropzone = document.getElementById("dropzone");
      if (dropzone) dropzone.focus();
    }
  }

  function init() {
    elements = {
      analyseButton: document.getElementById("analyseButton"),
      analyseButtonLabel: document.getElementById("analyseButtonLabel"),
      demoBanner: document.getElementById("demoBanner"),
      mockScenarioSelect: document.getElementById("mockScenarioSelect"),
      disableMockBtn: document.getElementById("disableMockBtn"),
      mockModeToggle: document.getElementById("mockModeToggle"),
      modeStatusDot: document.getElementById("modeStatusDot"),
      modeStatusText: document.getElementById("modeStatusText")
    };

    if (!elements.analyseButton) return;

    window.UploadModule.init({
      onFileSelected: function () {
        updateAnalyseButtonState();
        // Keep result panel clean when a new image replaces a previous one
        window.ResultsModule.showEmpty();
      },
      onFileRemoved: function () {
        updateAnalyseButtonState();
        window.ResultsModule.showEmpty();
      },
      onValidationError: function (error) {
        updateAnalyseButtonState();
        window.ResultsModule.showError({
          title: error.title,
          message: error.message,
          detail: error.detail,
          canRetry: false
        });
      }
    });

    window.ResultsModule.init({
      onAnalyseAnother: function () {
        resetWorkflow(false);
      },
      onRetry: function () {
        handleAnalyseClick();
      },
      onChooseAnother: function () {
        resetWorkflow(true);
      }
    });

    elements.analyseButton.addEventListener("click", handleAnalyseClick);

    elements.mockModeToggle.addEventListener("change", function (event) {
      setMockMode(event.target.checked);
    });

    elements.disableMockBtn.addEventListener("click", function () {
      setMockMode(false);
    });

    updateMockModeUI();
    updateAnalyseButtonState();
    window.ResultsModule.showEmpty();
  }

  document.addEventListener("DOMContentLoaded", init);
})();
