/**
 * effects.js — Pure Presentation & Animation Enhancer
 *
 * Strictly visual-only module (does NOT modify upload, validation, API, or result logic):
 * 1. Syncs the animated SVG circular confidence ring with #confidenceProgressBar's aria-valuenow.
 * 2. Renders lightweight floating ambient particles on a fixed background canvas.
 * 3. Automatically respects prefers-reduced-motion.
 */

(function () {
  "use strict";

  var RING_RADIUS = 38;
  var RING_CIRCUMFERENCE = 2 * Math.PI * RING_RADIUS;

  function prefersReducedMotion() {
    return (
      window.matchMedia &&
      window.matchMedia("(prefers-reduced-motion: reduce)").matches
    );
  }

  /**
   * Mirrors aria-valuenow and color status from #confidenceProgressBar / #confidenceFill
   * onto the decorative animated circular SVG gauge without touching results.js.
   */
  function initConfidenceRingSync() {
    var progressBar = document.getElementById("confidenceProgressBar");
    var linearFill = document.getElementById("confidenceFill");
    var ringArc = document.getElementById("confidenceRingArc");
    var ringValue = document.getElementById("confidenceRingValue");

    if (!progressBar || !ringArc || !ringValue) return;

    ringArc.style.strokeDasharray = String(RING_CIRCUMFERENCE);
    ringArc.style.strokeDashoffset = String(RING_CIRCUMFERENCE);

    function syncRing() {
      var raw = Number(progressBar.getAttribute("aria-valuenow"));
      var clamped = Number.isFinite(raw) ? Math.max(0, Math.min(100, raw)) : 0;
      var offset = RING_CIRCUMFERENCE * (1 - clamped / 100);

      ringArc.style.strokeDashoffset = offset.toFixed(2);
      ringValue.textContent = clamped.toFixed(1) + "%";

      ringArc.classList.remove("is-genuine", "is-manipulated", "is-uncertain");
      if (linearFill) {
        if (linearFill.classList.contains("is-uncertain")) {
          ringArc.classList.add("is-uncertain");
        } else if (linearFill.classList.contains("is-genuine")) {
          ringArc.classList.add("is-genuine");
        } else if (linearFill.classList.contains("is-manipulated")) {
          ringArc.classList.add("is-manipulated");
        }
      }
    }

    syncRing();

    var observer = new MutationObserver(syncRing);
    observer.observe(progressBar, {
      attributes: true,
      attributeFilter: ["aria-valuenow"]
    });
    if (linearFill) {
      observer.observe(linearFill, {
        attributes: true,
        attributeFilter: ["class", "style"]
      });
    }
  }

  /**
   * Subtle, lightweight particle network on a fixed non-interactive background canvas.
   * Disabled automatically under prefers-reduced-motion.
   */
  function initAmbientParticles() {
    var canvas = document.getElementById("ambientCanvas");
    if (!canvas || !canvas.getContext || prefersReducedMotion()) return;

    var ctx = canvas.getContext("2d");
    var dpr = Math.min(window.devicePixelRatio || 1, 2);
    var width = 0;
    var height = 0;
    var particles = [];
    var rafId = null;

    var COLORS = [
      "rgba(56, 189, 248, ",  // cyan
      "rgba(96, 165, 250, ",  // electric blue
      "rgba(167, 139, 250, "  // soft violet
    ];

    function createParticles() {
      var isCompact = width < 700;
      var count = isCompact ? 20 : 38;
      particles = [];

      for (var i = 0; i < count; i++) {
        particles.push({
          x: Math.random() * width,
          y: Math.random() * height,
          vx: (Math.random() - 0.5) * 0.22,
          vy: (Math.random() - 0.5) * 0.22,
          r: 1.2 + Math.random() * 1.8,
          alpha: 0.22 + Math.random() * 0.42,
          color: COLORS[i % COLORS.length]
        });
      }
    }

    function resize() {
      width = window.innerWidth;
      height = window.innerHeight;
      canvas.width = Math.floor(width * dpr);
      canvas.height = Math.floor(height * dpr);
      canvas.style.width = width + "px";
      canvas.style.height = height + "px";
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      createParticles();
    }

    function drawFrame() {
      ctx.clearRect(0, 0, width, height);

      var linkDist = width < 700 ? 95 : 135;

      // Subtle connecting lines between nearby particles
      for (var i = 0; i < particles.length; i++) {
        var p = particles[i];
        p.x += p.vx;
        p.y += p.vy;

        if (p.x < -10) p.x = width + 10;
        if (p.x > width + 10) p.x = -10;
        if (p.y < -10) p.y = height + 10;
        if (p.y > height + 10) p.y = -10;

        for (var j = i + 1; j < particles.length; j++) {
          var q = particles[j];
          var dx = p.x - q.x;
          var dy = p.y - q.y;
          var dist = Math.sqrt(dx * dx + dy * dy);
          if (dist < linkDist) {
            var lineAlpha = (1 - dist / linkDist) * 0.11;
            ctx.beginPath();
            ctx.strokeStyle = "rgba(56, 189, 248, " + lineAlpha.toFixed(3) + ")";
            ctx.lineWidth = 0.75;
            ctx.moveTo(p.x, p.y);
            ctx.lineTo(q.x, q.y);
            ctx.stroke();
          }
        }
      }

      // Soft glowing dots
      for (var k = 0; k < particles.length; k++) {
        var pt = particles[k];
        ctx.beginPath();
        ctx.arc(pt.x, pt.y, pt.r, 0, Math.PI * 2);
        ctx.fillStyle = pt.color + pt.alpha.toFixed(3) + ")";
        ctx.fill();
      }

      rafId = window.requestAnimationFrame(drawFrame);
    }

    resize();
    drawFrame();

    var resizeTimer = null;
    window.addEventListener("resize", function () {
      clearTimeout(resizeTimer);
      resizeTimer = setTimeout(resize, 160);
    });

    document.addEventListener("visibilitychange", function () {
      if (document.hidden && rafId) {
        window.cancelAnimationFrame(rafId);
        rafId = null;
      } else if (!document.hidden && !rafId && !prefersReducedMotion()) {
        drawFrame();
      }
    });
  }

  document.addEventListener("DOMContentLoaded", function () {
    initConfidenceRingSync();
    initAmbientParticles();
  });
})();
