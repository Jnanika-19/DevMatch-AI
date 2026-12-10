(() => {
  const feedback = document.getElementById("auth-feedback");
  const screens = Array.from(document.querySelectorAll("[data-screen]"));
  const loginForm = document.getElementById("login-form");
  const loginEmail = document.getElementById("login-email");
  const expiredConfigurationNotice = feedback.textContent.trim();
  const configurationUnavailable = expiredConfigurationNotice.startsWith("Sign-in is temporarily unavailable.");
  let activeScreen = "login";
  let resetToken = null;

  function showFeedback(message, kind = "error") {
    feedback.textContent = message;
    feedback.classList.toggle("login-alert-warning", kind === "warning");
    feedback.classList.toggle("login-alert-success", kind === "success");
    feedback.hidden = !message;
  }

  function restoreConfigurationNotice() {
    if (configurationUnavailable) {
      showFeedback(expiredConfigurationNotice, "warning");
    } else {
      showFeedback("", "error");
    }
  }

  function showScreen(name) {
    activeScreen = name;
    screens.forEach(screen => { screen.hidden = screen.dataset.screen !== name; });
    restoreConfigurationNotice();
  }

  async function postJson(path, values) {
    let response;
    try {
      response = await fetch(path, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(values),
      });
    } catch {
      throw new Error("Unable to reach the sign-in service. Check your connection and try again.");
    }
    const body = await response.json().catch(() => ({}));
    if (!response.ok) {
      const detail = Array.isArray(body.detail)
        ? body.detail.map(item => item.msg || "Please check your information.").join(" ")
        : body.detail;
      throw new Error(detail || "We couldn't complete that request. Please try again.");
    }
    return body;
  }

  function setFormBusy(form, busy, busyText) {
    const submit = form.querySelector('[type="submit"]');
    if (!submit) return;
    if (busy) {
      submit.dataset.idleText = submit.textContent;
      submit.textContent = busyText;
      submit.disabled = true;
      return;
    }
    submit.textContent = submit.dataset.idleText || submit.textContent;
    submit.disabled = false;
  }

  function passwordError(password) {
    if (password.length < 12 || password.length > 256) return "Use a password between 12 and 256 characters.";
    const kinds = [
      /[a-z]/.test(password),
      /[A-Z]/.test(password),
      /\d/.test(password),
      /[^A-Za-z0-9]/.test(password),
    ];
    return kinds.filter(Boolean).length < 3
      ? "Use at least three of these: lowercase, uppercase, number, and symbol."
      : "";
  }

  document.addEventListener("click", event => {
    const toggle = event.target.closest("[data-password-toggle]");
    if (toggle) {
      const input = document.getElementById(toggle.getAttribute("aria-controls"));
      const visible = input.type === "password";
      input.type = visible ? "text" : "password";
      const label = visible ? "Hide password" : "Show password";
      toggle.setAttribute("aria-label", label);
      toggle.setAttribute("title", label);
      toggle.setAttribute("aria-pressed", String(visible));
      toggle.classList.toggle("is-visible", visible);
      return;
    }

    const link = event.target.closest("[data-screen-link]");
    if (!link) return;
    showScreen(link.dataset.screenLink);
  });

  loginForm.addEventListener("submit", async event => {
    event.preventDefault();
    setFormBusy(loginForm, true, "Signing in…");
    showFeedback("");
    try {
      const response = await postJson("/login", {
        email: loginEmail.value,
        password: document.getElementById("login-password").value,
        next: loginForm.elements.next.value,
      });
      window.location.assign(response.next || "/");
    } catch (error) {
      showFeedback(error.message);
    } finally {
      setFormBusy(loginForm, false);
    }
  });

  document.getElementById("register-form").addEventListener("submit", async event => {
    event.preventDefault();
    const form = event.currentTarget;
    const password = form.elements.password.value;
    if (password !== form.elements.confirm_password.value) {
      showFeedback("The passwords do not match.");
      return;
    }
    const validationMessage = passwordError(password);
    if (validationMessage) {
      showFeedback(validationMessage);
      return;
    }
    setFormBusy(form, true, "Creating account…");
    showFeedback("");
    try {
      const response = await postJson("/api/auth/register", {
        name: form.elements.name.value,
        email: form.elements.email.value,
        password,
        confirm_password: form.elements.confirm_password.value,
      });
      if (response.verification_email_sent) {
        document.getElementById("success-heading").textContent = "Check your email";
        document.getElementById("success-message").textContent =
          "If this address can be registered, a verification link may be sent. You can also sign in now.";
      } else {
        document.getElementById("success-heading").textContent = "Account ready";
        document.getElementById("success-message").textContent =
          "If this address was available, your account has been created. You can sign in now.";
      }
      showScreen("success");
    } catch (error) {
      showFeedback(error.message);
    } finally {
      setFormBusy(form, false);
    }
  });

  document.getElementById("forgot-form").addEventListener("submit", async event => {
    event.preventDefault();
    const form = event.currentTarget;
    setFormBusy(form, true, "Requesting reset link…");
    showFeedback("");
    try {
      await postJson("/api/auth/forgot-password", { email: form.elements.email.value });
      document.getElementById("success-heading").textContent = "Check your email";
      document.getElementById("success-message").textContent =
        "If the account is eligible, a password-reset link may be sent. Check your inbox and spam folder.";
      showScreen("success");
    } catch (error) {
      showFeedback(error.message);
    } finally {
      setFormBusy(form, false);
    }
  });

  document.getElementById("reset-form").addEventListener("submit", async event => {
    event.preventDefault();
    const form = event.currentTarget;
    const password = form.elements.password.value;
    if (password !== form.elements.confirm_password.value) {
      showFeedback("The passwords do not match.");
      return;
    }
    const validationMessage = passwordError(password);
    if (validationMessage) {
      showFeedback(validationMessage);
      return;
    }
    if (!resetToken) {
      showFeedback("This password-reset link is invalid or has expired. Request a new link.");
      return;
    }
    setFormBusy(form, true, "Saving password…");
    showFeedback("");
    try {
      const response = await postJson("/api/auth/reset-password-link", {
        token: resetToken,
        password,
        confirm_password: form.elements.confirm_password.value,
      });
      resetToken = null;
      document.getElementById("success-heading").textContent = "Password updated";
      document.getElementById("success-message").textContent =
        response.detail || "Your password was reset. You can now sign in.";
      showScreen("success");
    } catch (error) {
      showFeedback("This password-reset link is invalid or has expired. Request a new link.");
    } finally {
      setFormBusy(form, false);
    }
  });

  document.querySelectorAll('[data-screen-link="login"]').forEach(button => {
    button.addEventListener("click", () => {
      document.getElementById("login-password").value = "";
    });
  });

  if (configurationUnavailable) {
    showFeedback(expiredConfigurationNotice, "warning");
    loginForm.querySelectorAll("input, button").forEach(control => { control.disabled = true; });
  } else if (expiredConfigurationNotice) {
    showFeedback(expiredConfigurationNotice);
  }

  const googleSignInLink = document.querySelector(".google-signin");
  if (googleSignInLink && loginForm?.elements?.next?.value && loginForm.elements.next.value !== "/") {
    googleSignInLink.href = `/auth/google/login?${new URLSearchParams({ next: loginForm.elements.next.value }).toString()}`;
  }

  const oauthError = new URLSearchParams(window.location.search).get("oauth_error");
  const oauthMessages = {
    cancelled: "Google sign-in was cancelled.",
    failed: "Google sign-in could not be completed. Please try again.",
    unavailable: "Google sign-in is not configured for this service.",
  };
  if (!configurationUnavailable && oauthMessages[oauthError]) {
    showFeedback(oauthMessages[oauthError]);
  }

  async function handleAuthLinkFragment() {
    const fragment = window.location.hash.slice(1);
    const separator = fragment.indexOf("=");
    if (separator < 0) return;

    const flow = fragment.slice(0, separator);
    if (flow !== "verify-email" && flow !== "reset-password") return;

    const token = fragment.slice(separator + 1);
    window.history.replaceState(
      window.history.state,
      "",
      `${window.location.pathname}${window.location.search}`,
    );

    if (!token) {
      showFeedback(
        flow === "verify-email"
          ? "This verification link is invalid or has expired."
          : "This password-reset link is invalid or has expired. Request a new link.",
      );
      return;
    }

    if (flow === "verify-email") {
      try {
        const response = await postJson("/api/auth/verify-email-link", { token });
        document.getElementById("success-heading").textContent = "Email verified";
        document.getElementById("success-message").textContent =
          response.detail || "Your email has been verified. You can now sign in.";
        showScreen("success");
      } catch {
        showFeedback("This verification link is invalid or has expired. Request a new link if needed.");
      }
      return;
    }

    resetToken = token;
    showScreen("reset");
    showFeedback("");
    document.getElementById("reset-password").focus();
  }

  handleAuthLinkFragment();
})();
