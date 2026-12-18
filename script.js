(() => {
  /* =========================================================
     1. Hero Video Mute Toggle
  ========================================================= */
  const heroVideo = document.getElementById("hero-video");
  const muteBtn = document.getElementById("toggle-mute-btn");
  if (heroVideo && muteBtn) {
    const syncMuteLabel = () => {
      muteBtn.textContent = heroVideo.muted ? "Unmute Audio" : "Mute Audio";
    };
    muteBtn.addEventListener("click", () => {
      heroVideo.muted = !heroVideo.muted;
      if (!heroVideo.muted && heroVideo.paused) {
        heroVideo.play().catch(() => {});
      }
      syncMuteLabel();
    });
    heroVideo.addEventListener("volumechange", syncMuteLabel);
    syncMuteLabel();
  }

  /* =========================================================
     2. Interactive Grounded Sensor Inspector (Before/After)
  ========================================================= */
  const INSPECTOR_CASES = {
    thermal: {
      rgb: "assets/compare/thermal_rgb.webp?v=bd5867fb2e",
      sensor: "assets/compare/thermal_sensor.webp?v=acab5f5263",
      instruction: '"Pick up the cold drink."',
      token: "<thermal>",
      badgeClass: "badge-thermal",
      target: '"bottles"',
      cmap: "inferno (0–60 °C)",
      desc:
        'The RGB view alone gives no clear indication of temperature. SAM3 segments the <code>"bottles"</code>, and the aligned thermal overlay shows the colder bottle in dark purple near the bottom of the image.'
    },
    acoustic: {
      rgb: "assets/compare/acoustic_rgb.webp?v=ebd2ca1c82",
      sensor: "assets/compare/acoustic_sensor.webp?v=2b21944700",
      instruction: '"Pick up the towel covering the ringing phone and place it into the basket."',
      token: "<acoustic>",
      badgeClass: "badge-acoustic",
      target: '"towels"',
      cmap: "plasma (beamforming dB)",
      desc:
        'A ringing phone is completely occluded beneath one of the towels. Digital beamforming from the Sipeed 6+1 microphone array is projected onto SAM3-segmented <code>"towels"</code>, highlighting the sound source in bright magenta.'
    },
    mmwave: {
      rgb: "assets/compare/mmwave_rgb.webp?v=bc008ea30f",
      sensor: "assets/compare/mmwave_sensor.webp?v=713727d9ef",
      instruction: '"Open the occupied box."',
      token: "<mmWave>",
      badgeClass: "badge-mmwave",
      target: '"boxes"',
      cmap: "viridis (60 GHz reflection dB)",
      desc:
        'Two closed cardboard boxes look identical in RGB. Calterah 60 GHz mmWave radar penetrates cardboard and overlays its reflection-intensity heatmap onto SAM3-segmented <code>"boxes"</code>, exposing the occupied box on the right.'
    }
  };

  const rangeEl = document.getElementById("compare-range");
  const beforeWrap = document.getElementById("compare-before-wrap");
  const dividerEl = document.getElementById("compare-divider");
  const rgbImg = document.getElementById("compare-rgb-img");
  const senImg = document.getElementById("compare-sensor-img");

  const instEl = document.getElementById("inspector-instruction");
  const tokenEl = document.getElementById("inspector-token");
  const targetEl = document.getElementById("inspector-target");
  const cmapEl = document.getElementById("inspector-cmap");
  const descEl = document.getElementById("inspector-desc");

  function setSliderPosition(pct) {
    const clamped = Math.max(0, Math.min(100, Number(pct)));
    if (beforeWrap) beforeWrap.style.clipPath = `inset(0 ${100 - clamped}% 0 0)`;
    if (dividerEl) dividerEl.style.left = `${clamped}%`;
    if (rangeEl) rangeEl.value = String(clamped);
  }

  if (rangeEl) {
    rangeEl.addEventListener("input", (e) => setSliderPosition(e.target.value));
    setSliderPosition(48);
  }

  document.querySelectorAll(".inspector-tab").forEach((btn) => {
    btn.addEventListener("click", () => {
      const key = btn.dataset.case;
      const cfg = INSPECTOR_CASES[key];
      if (!cfg) return;

      document.querySelectorAll(".inspector-tab").forEach((b) => {
        const active = b === btn;
        b.classList.toggle("is-active", active);
        b.setAttribute("aria-selected", active ? "true" : "false");
      });

      rgbImg.src = cfg.rgb;
      senImg.src = cfg.sensor;
      instEl.textContent = cfg.instruction;
      tokenEl.textContent = cfg.token;
      tokenEl.className = `code-val token-pill ${cfg.badgeClass}`;
      targetEl.textContent = cfg.target;
      cmapEl.textContent = cfg.cmap;
      descEl.innerHTML = cfg.desc;
      setSliderPosition(42);
    });
  });

  /* =========================================================
     3. Quantitative Bar Charts
  ========================================================= */
  function renderBarChart(containerId, items) {
    const el = document.getElementById(containerId);
    if (!el) return;
    el.innerHTML = items
      .map((it) => {
        const cls = it.ours ? "is-ours" : it.ablation ? "is-ablation" : "";
        return `
          <div class="bar-row ${cls}">
            <div class="bar-label" title="${it.label}">${it.label}</div>
            <div class="bar-track">
              <div class="bar-fill" style="width: ${it.value}%"></div>
            </div>
            <div class="bar-val">${it.value.toFixed(1)}%</div>
          </div>
        `;
      })
      .join("");
  }

  renderBarChart("chart-main", [
    { label: "MuseVLA (Pretrained)", value: 80.6, ours: true },
    { label: "MuseVLA (Real Only)", value: 76.4, ours: true },
    { label: "MuseVLA-RawAdapt", value: 59.7, ablation: true },
    { label: "MuseVLA-AllInput", value: 56.9, ablation: true },
    { label: "MuseVLA-Raw", value: 33.3 },
    { label: "π0-Raw", value: 27.8 },
    { label: "π0.5-Raw", value: 23.6 },
    { label: "MuseVLA-RGB", value: 22.2 },
    { label: "π0-RGB", value: 20.8 },
    { label: "π0.5-RGB", value: 19.4 }
  ]);

  renderBarChart("chart-unseen", [
    { label: "MuseVLA (Pretrained)", value: 66.7, ours: true },
    { label: "  ↳ Unseen Thermal", value: 75.0, ours: true },
    { label: "  ↳ Unseen mmWave", value: 68.8, ours: true },
    { label: "  ↳ Unseen Acoustic", value: 56.3, ours: true },
    { label: "w/o Synth. Overlay", value: 39.6, ablation: true },
    { label: "w/o Pretraining", value: 27.1, ablation: true },
    { label: "MuseVLA-Raw", value: 25.0 }
  ]);

  /* =========================================================
     4. Result Table Tabs
  ========================================================= */
  document.querySelectorAll(".table-tab").forEach((btn) => {
    btn.addEventListener("click", () => {
      const target = btn.dataset.table;
      document.querySelectorAll(".table-tab").forEach((b) =>
        b.classList.toggle("is-active", b === btn)
      );
      document.querySelectorAll(".table-panel").forEach((panel) =>
        panel.classList.toggle("is-active", panel.dataset.tablePanel === target)
      );
    });
  });

  /* =========================================================
     5. Trajectory Filter Chips
  ========================================================= */
  document.querySelectorAll(".filter-chip").forEach((chip) => {
    chip.addEventListener("click", () => {
      const filter = chip.dataset.filter;
      document.querySelectorAll(".filter-chip").forEach((c) =>
        c.classList.toggle("is-active", c === chip)
      );
      document.querySelectorAll(".traj-card").forEach((card) => {
        card.classList.toggle("is-hidden", card.dataset.category !== filter);
      });
    });
  });

  /* =========================================================
     6. BibTeX Copy Button
  ========================================================= */
  const copyBtn = document.getElementById("copy-bibtex-btn");
  const bibCode = document.getElementById("bibtex-code");
  if (copyBtn && bibCode) {
    copyBtn.addEventListener("click", async () => {
      try {
        await navigator.clipboard.writeText(bibCode.textContent);
        const orig = copyBtn.textContent;
        copyBtn.textContent = "Copied!";
        setTimeout(() => {
          copyBtn.textContent = orig;
        }, 1800);
      } catch {
        const range = document.createRange();
        range.selectNodeContents(bibCode);
        const sel = window.getSelection();
        sel.removeAllRanges();
        sel.addRange(range);
        document.execCommand("copy");
        copyBtn.textContent = "Copied!";
        setTimeout(() => {
          copyBtn.textContent = "Copy BibTeX";
        }, 1800);
      }
    });
  }

  /* =========================================================
     7. Image Lightbox Modal
  ========================================================= */
  const lightbox = document.getElementById("lightbox");
  const lightboxImg = document.getElementById("lightbox-img");
  const lightboxCap = document.getElementById("lightbox-cap");
  const lightboxClose = document.getElementById("lightbox-close");

  function closeLightbox() {
    if (!lightbox) return;
    lightbox.classList.remove("is-open");
    lightbox.setAttribute("aria-hidden", "true");
  }

  document.querySelectorAll(".zoomable").forEach((img) => {
    img.addEventListener("click", () => {
      if (!lightbox || !lightboxImg) return;
      lightboxImg.src = img.src;
      lightboxImg.alt = img.alt;
      lightboxCap.textContent = img.alt || "";
      lightbox.classList.add("is-open");
      lightbox.setAttribute("aria-hidden", "false");
    });
  });

  if (lightboxClose) lightboxClose.addEventListener("click", closeLightbox);
  if (lightbox) {
    lightbox.addEventListener("click", (e) => {
      if (e.target === lightbox) closeLightbox();
    });
  }
  document.addEventListener("keydown", (e) => {
    if (e.key === "Escape") closeLightbox();
  });
})();
