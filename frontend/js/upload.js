/**
 * upload.js — Image Upload, Validation, Drag-and-Drop & Preview Module
 *
 * Responsibilities:
 * - Validate image extension, MIME type, size (<= 5 MB), and binary file header.
 * - Verify that the selected image actually decodes in the browser (catches corrupt files).
 * - Display image preview, file name, formatted file size, and dimensions.
 * - Handle drag-and-drop, Browse Image button, keyboard activation, and Remove Image.
 */

(function (global) {
  "use strict";

  var MAX_FILE_SIZE_BYTES = 5 * 1024 * 1024; // 5 MB
  var ALLOWED_EXTENSIONS = [".jpg", ".jpeg", ".png"];
  var ALLOWED_MIME_TYPES = ["image/jpeg", "image/png"];

  var state = {
    selectedFile: null,
    previewUrl: null,
    validationToken: 0,
    callbacks: {
      onFileSelected: function () {},
      onFileRemoved: function () {},
      onValidationError: function () {}
    }
  };

  var elements = {};

  function formatBytes(bytes) {
    if (!Number.isFinite(bytes) || bytes < 0) return "0 B";
    if (bytes < 1024) return bytes + " B";
    var kb = bytes / 1024;
    if (kb < 1024) return kb.toFixed(1) + " KB";
    var mb = kb / 1024;
    return mb.toFixed(2) + " MB";
  }

  function getFileExtension(filename) {
    var index = String(filename || "").lastIndexOf(".");
    if (index === -1) return "";
    return filename.slice(index).toLowerCase();
  }

  /**
   * Check magic bytes (file signature) so renamed non-image files are rejected.
   * JPEG starts with FF D8 FF; PNG starts with 89 50 4E 47 0D 0A 1A 0A.
   */
  function hasValidImageSignature(file) {
    return file.slice(0, 8).arrayBuffer().then(function (buffer) {
      var bytes = new Uint8Array(buffer);
      if (bytes.length < 4) return false;

      var isJpeg = bytes[0] === 0xff && bytes[1] === 0xd8 && bytes[2] === 0xff;
      var isPng =
        bytes.length >= 8 &&
        bytes[0] === 0x89 &&
        bytes[1] === 0x50 &&
        bytes[2] === 0x4e &&
        bytes[3] === 0x47 &&
        bytes[4] === 0x0d &&
        bytes[5] === 0x0a &&
        bytes[6] === 0x1a &&
        bytes[7] === 0x0a;

      return isJpeg || isPng;
    });
  }

  /**
   * Verify the file can actually be decoded as an image in the browser.
   */
  function verifyImageDecode(objectUrl) {
    return new Promise(function (resolve, reject) {
      var probe = new Image();
      probe.onload = function () {
        if (probe.naturalWidth > 0 && probe.naturalHeight > 0) {
          resolve({ width: probe.naturalWidth, height: probe.naturalHeight });
        } else {
          reject(new Error("Invalid image dimensions"));
        }
      };
      probe.onerror = function () {
        reject(new Error("Unable to decode image"));
      };
      probe.src = objectUrl;
    });
  }

  function revokePreviewUrl() {
    if (state.previewUrl) {
      URL.revokeObjectURL(state.previewUrl);
      state.previewUrl = null;
    }
  }

  function showInlineError(message) {
    if (elements.validationAlertText && elements.validationAlert) {
      elements.validationAlertText.textContent = message;
      elements.validationAlert.hidden = false;
    }
    if (elements.dropzone) {
      elements.dropzone.classList.add("has-error");
    }
  }

  function clearInlineError() {
    if (elements.validationAlert) {
      elements.validationAlert.hidden = true;
    }
    if (elements.validationAlertText) {
      elements.validationAlertText.textContent = "";
    }
    if (elements.dropzone) {
      elements.dropzone.classList.remove("has-error");
    }
  }

  function clearPreviewUI() {
    revokePreviewUrl();
    state.selectedFile = null;

    if (elements.imageInput) {
      elements.imageInput.value = "";
    }
    if (elements.previewImage) {
      elements.previewImage.removeAttribute("src");
    }
    if (elements.previewFileName) {
      elements.previewFileName.textContent = "";
      elements.previewFileName.removeAttribute("title");
    }
    if (elements.previewFileSize) {
      elements.previewFileSize.textContent = "";
    }
    if (elements.previewCard) {
      elements.previewCard.hidden = true;
    }
  }

  function reportError(title, message, detail) {
    clearPreviewUI();
    showInlineError(message);
    state.callbacks.onValidationError({
      title: title,
      message: message,
      detail: detail || ""
    });
  }

  function validateAndSelectFile(file) {
    if (!file) return;

    var currentToken = ++state.validationToken;
    clearInlineError();

    var extension = getFileExtension(file.name);
    var mimeValid = !file.type || ALLOWED_MIME_TYPES.indexOf(file.type.toLowerCase()) !== -1;
    var extensionValid = ALLOWED_EXTENSIONS.indexOf(extension) !== -1;

    // 1. Format check (extension + MIME)
    if (!extensionValid || !mimeValid) {
      reportError(
        "Unsupported file format",
        "Please upload a JPG, JPEG, or PNG image file.",
        "Selected file: " + (file.name || "unknown") + (file.type ? " (" + file.type + ")" : "")
      );
      return;
    }

    // 2. Empty file check
    if (file.size === 0) {
      reportError(
        "Corrupted image file",
        "This file appears to be empty and cannot be analysed. Please choose another image."
      );
      return;
    }

    // 3. Size check (max 5 MB)
    if (file.size > MAX_FILE_SIZE_BYTES) {
      reportError(
        "File exceeds 5 MB limit",
        "This image is " + formatBytes(file.size) + ", which exceeds the 5 MB maximum upload size.",
        "Compress or resize the image to 5 MB or smaller, then try again."
      );
      return;
    }

    // 4. Magic-bytes signature + browser decode verification
    hasValidImageSignature(file)
      .then(function (isValidSignature) {
        if (currentToken !== state.validationToken) return;

        if (!isValidSignature) {
          reportError(
            "Corrupted or unsupported image",
            "The file contents do not match a valid JPG or PNG image. Please select another file.",
            "Renaming a non-image file to .jpg or .png is not supported."
          );
          return;
        }

        var objectUrl = URL.createObjectURL(file);
        return verifyImageDecode(objectUrl).then(
          function (dimensions) {
            if (currentToken !== state.validationToken) {
              URL.revokeObjectURL(objectUrl);
              return;
            }

            // Replace any previous preview cleanly
            revokePreviewUrl();
            state.selectedFile = file;
            state.previewUrl = objectUrl;

            elements.previewImage.src = objectUrl;
            elements.previewImage.alt = "Preview of " + file.name;
            elements.previewFileName.textContent = file.name;
            elements.previewFileName.title = file.name;
            elements.previewFileSize.textContent =
              formatBytes(file.size) + " \u00B7 " + dimensions.width + " \u00D7 " + dimensions.height + " px";
            elements.previewCard.hidden = false;

            state.callbacks.onFileSelected({
              file: file,
              previewUrl: objectUrl,
              dimensions: dimensions
            });
          },
          function () {
            URL.revokeObjectURL(objectUrl);
            if (currentToken !== state.validationToken) return;

            reportError(
              "Corrupted image file",
              "This image could not be decoded or previewed. Please try a different JPG or PNG file."
            );
          }
        );
      })
      .catch(function () {
        if (currentToken !== state.validationToken) return;
        reportError(
          "Corrupted image file",
          "This file could not be read by your browser. Please try another image."
        );
      });
  }

  function removeFile() {
    state.validationToken += 1;
    clearInlineError();
    clearPreviewUI();
    state.callbacks.onFileRemoved();
  }

  function setLocked(isLocked) {
    if (elements.browseButton) elements.browseButton.disabled = isLocked;
    if (elements.removeButton) elements.removeButton.disabled = isLocked;
    if (elements.imageInput) elements.imageInput.disabled = isLocked;
    if (elements.dropzone) {
      elements.dropzone.setAttribute("aria-disabled", isLocked ? "true" : "false");
    }
  }

  function openFileDialog() {
    if (elements.imageInput && !elements.imageInput.disabled) {
      elements.imageInput.click();
    }
  }

  function handleDragOver(event) {
    event.preventDefault();
    event.stopPropagation();
    if (!elements.imageInput.disabled) {
      elements.dropzone.classList.add("is-dragover");
    }
  }

  function handleDragLeave(event) {
    event.preventDefault();
    event.stopPropagation();
    // Only clear highlight when actually leaving the dropzone bounds
    if (event.target === elements.dropzone || !elements.dropzone.contains(event.relatedTarget)) {
      elements.dropzone.classList.remove("is-dragover");
    }
  }

  function handleDrop(event) {
    event.preventDefault();
    event.stopPropagation();
    elements.dropzone.classList.remove("is-dragover");

    if (elements.imageInput.disabled) return;

    var files = event.dataTransfer && event.dataTransfer.files;
    if (!files || files.length === 0) return;

    if (files.length > 1) {
      showInlineError("Multiple files detected. Analysing the first file: " + files[0].name);
    }
    validateAndSelectFile(files[0]);
  }

  function init(callbacks) {
    state.callbacks = Object.assign({}, state.callbacks, callbacks || {});

    elements = {
      dropzone: document.getElementById("dropzone"),
      imageInput: document.getElementById("imageInput"),
      browseButton: document.getElementById("browseButton"),
      validationAlert: document.getElementById("validationAlert"),
      validationAlertText: document.getElementById("validationAlertText"),
      previewCard: document.getElementById("previewCard"),
      previewImage: document.getElementById("previewImage"),
      previewFileName: document.getElementById("previewFileName"),
      previewFileSize: document.getElementById("previewFileSize"),
      removeButton: document.getElementById("removeButton")
    };

    if (!elements.dropzone || !elements.imageInput) return;

    // Browse button opens file picker (stopPropagation avoids double-trigger with dropzone click)
    elements.browseButton.addEventListener("click", function (event) {
      event.stopPropagation();
      openFileDialog();
    });

    // Clicking anywhere on the dropzone opens file picker
    elements.dropzone.addEventListener("click", function () {
      openFileDialog();
    });

    // Keyboard accessibility (Enter / Space on dropzone)
    elements.dropzone.addEventListener("keydown", function (event) {
      if (event.key === "Enter" || event.key === " ") {
        event.preventDefault();
        openFileDialog();
      }
    });

    // File input selection
    elements.imageInput.addEventListener("change", function (event) {
      var files = event.target.files;
      if (files && files.length > 0) {
        validateAndSelectFile(files[0]);
      }
    });

    // Drag and drop events
    ["dragenter", "dragover"].forEach(function (eventName) {
      elements.dropzone.addEventListener(eventName, handleDragOver);
    });
    elements.dropzone.addEventListener("dragleave", handleDragLeave);
    elements.dropzone.addEventListener("drop", handleDrop);

    // Prevent the browser from navigating away if a file is accidentally dropped outside the dropzone
    window.addEventListener("dragover", function (event) {
      event.preventDefault();
    });
    window.addEventListener("drop", function (event) {
      event.preventDefault();
    });

    // Remove Image button
    elements.removeButton.addEventListener("click", removeFile);
  }

  global.UploadModule = {
    init: init,
    getSelectedFile: function () {
      return state.selectedFile;
    },
    getPreviewUrl: function () {
      return state.previewUrl;
    },
    removeFile: removeFile,
    showInlineError: showInlineError,
    clearInlineError: clearInlineError,
    setLocked: setLocked,
    openFileDialog: openFileDialog,
    formatBytes: formatBytes,
    MAX_FILE_SIZE_BYTES: MAX_FILE_SIZE_BYTES
  };
})(window);
