/**
 * results.js — Analysis Result Panel Rendering & Actions Module
 *
 * Responsibilities:
 * - Manage the 4 panel states: Empty, Loading, Error, and Success Result.
 * - Render verdict, confidence visualisation, uncertainty notice, thumbnail,
 *   model information table, and Responsible AI disclaimer safely using textContent.
 * - Provide Copy Result (with fallback) and Analyse Another Image actions.
 */

(function (global) {
  "use strict";

  var DEFAULT_DISCLAIMER =
    "This is an AI prediction, not proof of authenticity. Results may be wrong and are not legal or forensic certification.";
  var DEFAULT_CATEGORIES = "Genuine, Potentially Manipulated";
  var UNCERTAINTY_THRESHOLD = 0.7;

  var elements = {};
  var lastResultSummaryText = "";
  var copyResetTimer = null;

  var ICONS = {
    warning:
      '<svg width="24" height="24" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.1" stroke-linecap="round" stroke-linejoin="round">' +
      '<path d="M10.29 3.86L1.82 18a2 2 0 0 0 1.71 3h16.94a2 2 0 0 0 1.71-3L13.71 3.86a2 2 0 0 0-3.42 0z"></path>' +
      '<line x1="12" y1="9" x2="12" y2="13"></line>' +
      '<line x1="12" y1="17" x2="12.01" y2="17"></line>' +
      "</svg>",
    check:
      '<svg width="24" height="24" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round">' +
      '<path d="M12 22s8-4 8-10V5l-8-3-8 3v7c0 6 8 10 8 10z"></path>' +
      '<polyline points="9 12 11 14 15 10"></polyline>' +
      "</svg>"
  };

  function hideAllStates() {
    elements.stateEmpty.hidden = true;
    elements.stateLoading.hidden = true;
    elements.stateError.hidden = true;
    elements.stateResult.hidden = true;
  }

  function clearCopyFeedback() {
    if (copyResetTimer) {
      clearTimeout(copyResetTimer);
      copyResetTimer = null;
    }
    elements.copyButtonLabel.textContent = "Copy Result";
    elements.copyFeedback.hidden = true;
    elements.copyFeedback.textContent = "";
  }

  function showEmpty() {
    hideAllStates();
    clearCopyFeedback();
    lastResultSummaryText = "";
    elements.stateEmpty.hidden = false;
  }

  function showLoading(subtitleText) {
    hideAllStates();
    clearCopyFeedback();
    elements.loadingSubtitle.textContent =
      subtitleText || "Sending image to POST /api/analyze for inspection.";
    elements.stateLoading.hidden = false;
  }

  function showError(options) {
    var opts = options || {};
    hideAllStates();
    clearCopyFeedback();

    elements.errorTitle.textContent = opts.title || "Unable to analyse image";
    elements.errorMessage.textContent =
      opts.message || "An unexpected error occurred. Please try again.";

    if (opts.detail) {
      elements.errorDetail.textContent = opts.detail;
      elements.errorDetail.hidden = false;
    } else {
      elements.errorDetail.textContent = "";
      elements.errorDetail.hidden = true;
    }

    elements.retryButton.hidden = opts.canRetry === false;
    elements.stateError.hidden = false;
  }

  function normalizePredictionClass(rawClass) {
    var value = String(rawClass || "").trim().toLowerCase().replace(/[\s-]+/g, "_");
    if (value === "genuine" || value === "real" || value === "authentic") {
      return {
        key: "genuine",
        label: "Genuine"
      };
    }
    if (
      value === "potentially_manipulated" ||
      value === "manipulated" ||
      value === "fake" ||
      value === "deepfake"
    ) {
      return {
        key: "manipulated",
        label: "Potentially Manipulated"
      };
    }
    return null;
  }

  /**
   * Render a validated API response inside the Result panel.
   * Returns true on success or false if payload structure is invalid.
   */
  function showResult(payload, fileMeta, options) {
    var opts = options || {};
    var normalized = normalizePredictionClass(payload && payload.predicted_class);
    var confidence = Number(payload && payload.confidence);

    if (!normalized || !Number.isFinite(confidence) || confidence < 0 || confidence > 1) {
      showError({
        title: "Invalid response from backend",
        message:
          "The server returned an unexpected result format. Please check the Flask API response contract.",
        detail:
          "Expected predicted_class ('genuine' or 'potentially_manipulated') and confidence between 0 and 1."
      });
      return false;
    }

    hideAllStates();
    clearCopyFeedback();

    var percentNumber = (confidence * 100).toFixed(1);
    var percentLabel = percentNumber + "%";
    var isUncertain = confidence < UNCERTAINTY_THRESHOLD;

    var fileName = (fileMeta && fileMeta.name) || "Uploaded image";
    var modelName = (payload.model_name && String(payload.model_name).trim()) || "Not provided";
    var modelVersion = (payload.model_version && String(payload.model_version).trim()) || "Not provided";
    var disclaimer = (payload.disclaimer && String(payload.disclaimer).trim()) || DEFAULT_DISCLAIMER;
    var supportedCategories =
      Array.isArray(payload.supported_categories) && payload.supported_categories.length > 0
        ? payload.supported_categories.join(", ")
        : DEFAULT_CATEGORIES;

    // Show unmistakable warning strip if this came from opt-in dev mock mode
    elements.mockResultTag.hidden = !opts.isMock;

    // Verdict card styling & icon
    elements.verdictCard.classList.remove("is-genuine", "is-manipulated");
    elements.verdictCard.classList.add(
      normalized.key === "genuine" ? "is-genuine" : "is-manipulated"
    );
    elements.verdictIcon.innerHTML =
      normalized.key === "genuine" ? ICONS.check : ICONS.warning;
    elements.verdictLabel.textContent = normalized.label;

    // Low-confidence uncertainty warning (< 70%)
    elements.uncertaintyBanner.hidden = !isUncertain;

    // Confidence score text & progress bar
    elements.confidencePercent.textContent = percentLabel;
    elements.confidenceProgressBar.setAttribute("aria-valuenow", percentNumber);

    elements.confidenceFill.classList.remove("is-genuine", "is-manipulated", "is-uncertain");
    if (isUncertain) {
      elements.confidenceFill.classList.add("is-uncertain");
    } else if (normalized.key === "genuine") {
      elements.confidenceFill.classList.add("is-genuine");
    } else {
      elements.confidenceFill.classList.add("is-manipulated");
    }
    elements.confidenceFill.style.width = percentLabel;

    // Analysed image thumbnail
    if (fileMeta && fileMeta.previewUrl) {
      elements.resultThumbImg.src = fileMeta.previewUrl;
      elements.resultThumbImg.alt = "Analysed image: " + fileName;
    } else {
      elements.resultThumbImg.removeAttribute("src");
      elements.resultThumbImg.alt = "Analysed image unavailable";
    }

    // Metadata table
    elements.metaFileName.textContent = fileName;
    elements.metaCategory.textContent = normalized.label;
    elements.metaConfidence.textContent = percentLabel + " (model score)";
    elements.metaModelName.textContent = modelName;
    elements.metaModelVersion.textContent = modelVersion;
    elements.metaCategories.textContent = supportedCategories;

    // Disclaimer
    elements.disclaimerText.textContent = disclaimer;

    // Plain-text summary for Copy Result button
    var summaryLines = [];
    if (opts.isMock) {
      summaryLines.push("[DEMO DATA — NOT A REAL AI PREDICTION]");
    }
    summaryLines.push("Multimedia Deepfake Detection System — Analysis Result");
    summaryLines.push("File name: " + fileName);
    summaryLines.push("Prediction verdict: " + normalized.label);
    summaryLines.push("Confidence score: " + percentLabel + " (model score)");
    if (isUncertain) {
      summaryLines.push("Uncertainty notice: Confidence score is below 70%. Verify independently.");
    }
    summaryLines.push("Model name: " + modelName);
    summaryLines.push("Model version: " + modelVersion);
    summaryLines.push("Supported categories: " + supportedCategories);
    summaryLines.push("Disclaimer: " + disclaimer);
    lastResultSummaryText = summaryLines.join("\n");

    elements.stateResult.hidden = false;
    return true;
  }

  function copyWithFallback(text) {
    if (navigator.clipboard && navigator.clipboard.writeText) {
      return navigator.clipboard.writeText(text);
    }

    return new Promise(function (resolve, reject) {
      try {
        var textarea = document.createElement("textarea");
        textarea.value = text;
        textarea.setAttribute("readonly", "");
        textarea.style.position = "fixed";
        textarea.style.left = "-9999px";
        document.body.appendChild(textarea);
        textarea.select();
        var ok = document.execCommand("copy");
        document.body.removeChild(textarea);
        if (ok) resolve();
        else reject(new Error("execCommand copy failed"));
      } catch (err) {
        reject(err);
      }
    });
  }

  function handleCopyResult() {
    if (!lastResultSummaryText) return;

    copyWithFallback(lastResultSummaryText)
      .then(function () {
        elements.copyButtonLabel.textContent = "Copied!";
        elements.copyFeedback.textContent = "Result summary copied to your clipboard.";
        elements.copyFeedback.hidden = false;

        if (copyResetTimer) clearTimeout(copyResetTimer);
        copyResetTimer = setTimeout(clearCopyFeedback, 2800);
      })
      .catch(function () {
        elements.copyFeedback.textContent = "Could not copy automatically. Please copy the details manually.";
        elements.copyFeedback.hidden = false;
      });
  }

  function init(callbacks) {
    var cb = callbacks || {};

    elements = {
      stateEmpty: document.getElementById("stateEmpty"),
      stateLoading: document.getElementById("stateLoading"),
      loadingSubtitle: document.getElementById("loadingSubtitle"),
      stateError: document.getElementById("stateError"),
      errorTitle: document.getElementById("errorTitle"),
      errorMessage: document.getElementById("errorMessage"),
      errorDetail: document.getElementById("errorDetail"),
      retryButton: document.getElementById("retryButton"),
      errorChooseButton: document.getElementById("errorChooseButton"),
      stateResult: document.getElementById("stateResult"),
      mockResultTag: document.getElementById("mockResultTag"),
      verdictCard: document.getElementById("verdictCard"),
      verdictIcon: document.getElementById("verdictIcon"),
      verdictLabel: document.getElementById("verdictLabel"),
      uncertaintyBanner: document.getElementById("uncertaintyBanner"),
      confidencePercent: document.getElementById("confidencePercent"),
      confidenceProgressBar: document.getElementById("confidenceProgressBar"),
      confidenceFill: document.getElementById("confidenceFill"),
      resultThumbImg: document.getElementById("resultThumbImg"),
      metaFileName: document.getElementById("metaFileName"),
      metaCategory: document.getElementById("metaCategory"),
      metaConfidence: document.getElementById("metaConfidence"),
      metaModelName: document.getElementById("metaModelName"),
      metaModelVersion: document.getElementById("metaModelVersion"),
      metaCategories: document.getElementById("metaCategories"),
      copyResultButton: document.getElementById("copyResultButton"),
      copyButtonLabel: document.getElementById("copyButtonLabel"),
      analyseAnotherButton: document.getElementById("analyseAnotherButton"),
      copyFeedback: document.getElementById("copyFeedback"),
      disclaimerText: document.getElementById("disclaimerText")
    };

    if (!elements.stateEmpty) return;

    elements.copyResultButton.addEventListener("click", handleCopyResult);
    elements.analyseAnotherButton.addEventListener("click", function () {
      if (typeof cb.onAnalyseAnother === "function") cb.onAnalyseAnother();
    });
    elements.retryButton.addEventListener("click", function () {
      if (typeof cb.onRetry === "function") cb.onRetry();
    });
    elements.errorChooseButton.addEventListener("click", function () {
      if (typeof cb.onChooseAnother === "function") cb.onChooseAnother();
    });
  }

  global.ResultsModule = {
    init: init,
    showEmpty: showEmpty,
    showLoading: showLoading,
    showError: showError,
    showResult: showResult
  };
})(window);
