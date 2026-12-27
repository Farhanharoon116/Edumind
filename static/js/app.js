/* EduMind AI — Lightweight Vanilla JS Interactions */
document.addEventListener("DOMContentLoaded", () => {
  // 1. Mobile sidebar toggle
  const sidebar = document.getElementById("emSidebar");
  const backdrop = document.getElementById("emSidebarBackdrop");
  const toggleBtn = document.getElementById("emSidebarToggle");
  if (sidebar && backdrop && toggleBtn) {
    const closeSidebar = () => {
      sidebar.classList.remove("show");
      backdrop.classList.remove("show");
    };
    toggleBtn.addEventListener("click", () => {
      sidebar.classList.toggle("show");
      backdrop.classList.toggle("show");
    });
    backdrop.addEventListener("click", closeSidebar);
  }

  // 2. Scroll reveal animations (respects prefers-reduced-motion)
  const reveals = document.querySelectorAll(".lp-reveal");
  if (reveals.length) {
    const prefersReduced = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
    if (prefersReduced || !("IntersectionObserver" in window)) {
      reveals.forEach((el) => el.classList.add("is-visible"));
    } else {
      const obs = new IntersectionObserver(
        (entries) => {
          entries.forEach((e) => {
            if (e.isIntersecting) {
              e.target.classList.add("is-visible");
              obs.unobserve(e.target);
            }
          });
        },
        { threshold: 0.14 }
      );
      reveals.forEach((el) => obs.observe(el));
    }
  }

  // 3. Password visibility toggle buttons
  document.querySelectorAll("[data-toggle-password]").forEach((btn) => {
    btn.addEventListener("click", () => {
      const input = document.getElementById(btn.dataset.togglePassword);
      if (!input) return;
      const isPass = input.type === "password";
      input.type = isPass ? "text" : "password";
      const icon = btn.querySelector("i");
      if (icon) {
        icon.className = isPass ? "bi bi-eye-slash" : "bi bi-eye";
      }
    });
  });

  // 4. Prevent duplicate form submissions & show loading state
  document.querySelectorAll("form[data-loading]").forEach((form) => {
    form.addEventListener("submit", () => {
      const submitBtn = form.querySelector('button[type="submit"]');
      if (submitBtn && !submitBtn.disabled) {
        submitBtn.disabled = true;
        const label = submitBtn.dataset.loadingText || "Processing...";
        submitBtn.innerHTML = `<span class="spinner-border spinner-border-sm me-2" role="status" aria-hidden="true"></span>${label}`;
      }
    });
  });

  // 5. Copy-to-clipboard buttons for AI outputs
  document.querySelectorAll("[data-copy-target]").forEach((btn) => {
    btn.addEventListener("click", async () => {
      const target = document.querySelector(btn.dataset.copyTarget);
      if (!target) return;
      try {
        await navigator.clipboard.writeText(target.innerText.trim());
        const original = btn.innerHTML;
        btn.innerHTML = '<i class="bi bi-check2 me-1"></i>Copied';
        setTimeout(() => { btn.innerHTML = original; }, 1600);
      } catch {
        // Silent fallback if clipboard API unavailable
      }
    });
  });
});
