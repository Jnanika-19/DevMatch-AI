(() => {
  const feedback = document.getElementById("auth-feedback");
  const screens = Array.from(document.querySelectorAll("[data-screen]"));
  const loginForm = document.getElementById("login-form");
  const loginEmail = document.getElementById("login-email");
  const otpCode = document.getElementById("otp-code");
  const resendButton = document.getElementById("resend-otp");
  const countdown = document.getElementById("otp-countdown");
  const otpInstructions = document.getElementById("otp-instructions");
  const expiredConfigurationNotice = feedback.textContent.trim();
  const configurationUnavailable = expiredConfigurationNotice.startsWith("Sign-in is temporarily unavailable.");
  let activeScreen = "login";
  let otpPurpose = "email_verification";
  let otpEmail = "";
  let otpReturnScreen = "register";
  let resendAfter = 0;
  let expiresAt = 0;
  let countdownTimer = null;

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
    if (name !== "otp" && countdownTimer !== null) {
      window.clearInterval(countdownTimer);
      countdownTimer = null;
    }
    if (name === "otp") {
      otpCode.value = "";
      otpCode.disabled = false;
      document.getElementById("verify-otp-button").disabled = false;
      window.setTimeout(() => otpCode.focus(), 0);
    }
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

  function startCountdown(expiresIn, resendIn) {
    if (countdownTimer !== null) window.clearInterval(countdownTimer);
    const now = Date.now();
    expiresAt = now + Math.max(0, expiresIn) * 1000;
    resendAfter = now + Math.max(0, resendIn) * 1000;
    const update = () => {
      const current = Date.now();
      const resendSeconds = Math.max(0, Math.ceil((resendAfter - current) / 1000));
      const expirySeconds = Math.max(0, Math.ceil((expiresAt - current) / 1000));
      resendButton.disabled = resendSeconds > 0;
      if (expirySeconds === 0) {
        otpCode.disabled = true;
        document.getElementById("verify-otp-button").disabled = true;
        countdown.textContent = "This code has expired. Request a new one.";
      } else {
        const format = seconds => `${String(Math.floor(seconds / 60)).padStart(2, "0")}:${String(seconds % 60).padStart(2, "0")}`;
        countdown.textContent = resendSeconds > 0
          ? `Resend available in ${format(resendSeconds)} · Code expires in ${format(expirySeconds)}`
          : `Code expires in ${format(expirySeconds)}`;
      }
      if (expirySeconds === 0 && resendSeconds === 0) {
        window.clearInterval(countdownTimer);
        countdownTimer = null;
      }
    };
    update();
    countdownTimer = window.setInterval(update, 1000);
  }

  function beginOtp(purpose, email, response, returnScreen) {
    otpPurpose = purpose;
    otpEmail = email;
    otpReturnScreen = returnScreen;
    const destination = document.getElementById("otp-destination");
    destination.textContent = email;
    otpInstructions.textContent = purpose === "email_verification"
      ? "If this address can be registered, a verification code will be sent to:"
      : "If an account exists, a reset code may be sent to:";
    showScreen("otp");
    showFeedback(response.detail || "Check your inbox if email delivery is available.", "success");
    startCountdown(response.expires_in_seconds || 480, response.resend_after_seconds || 60);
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
    const target = link.dataset.screenLink;
    if (target === "otp-back") {
      showScreen(otpReturnScreen);
    } else {
      showScreen(target);
    }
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
    setFormBusy(form, true, "Sending verification code…");
    showFeedback("");
    try {
      const response = await postJson("/api/auth/register", {
        name: form.elements.name.value,
        email: form.elements.email.value,
        password,
        confirm_password: form.elements.confirm_password.value,
      });
      beginOtp("email_verification", form.elements.email.value.trim(), response, "register");
    } catch (error) {
      showFeedback(error.message);
    } finally {
      setFormBusy(form, false);
    }
  });

  document.getElementById("forgot-form").addEventListener("submit", async event => {
    event.preventDefault();
    const form = event.currentTarget;
    setFormBusy(form, true, "Requesting code…");
    showFeedback("");
    try {
      const response = await postJson("/api/auth/forgot-password", { email: form.elements.email.value });
      beginOtp("password_reset", form.elements.email.value.trim(), response, "forgot");
    } catch (error) {
      showFeedback(error.message);
    } finally {
      setFormBusy(form, false);
    }
  });

  document.getElementById("otp-form").addEventListener("submit", async event => {
    event.preventDefault();
    const form = event.currentTarget;
    const endpoint = otpPurpose === "email_verification"
      ? "/api/auth/verify-email-otp"
      : "/api/auth/verify-reset-otp";
    setFormBusy(form, true, "Verifying…");
    showFeedback("");
    try {
      const response = await postJson(endpoint, { email: otpEmail, otp: form.elements.otp.value });
      if (otpPurpose === "email_verification") {
        document.getElementById("success-heading").textContent = "Email verified";
        document.getElementById("success-message").textContent = response.detail;
        showScreen("success");
      } else {
        showScreen("reset");
        document.getElementById("reset-password").focus();
      }
      showFeedback(response.detail, "success");
    } catch (error) {
      showFeedback(error.message);
    } finally {
      setFormBusy(form, false);
      if (activeScreen === "otp") {
        document.getElementById("verify-otp-button").disabled = Date.now() >= expiresAt;
      }
    }
  });

  document.getElementById("resend-otp").addEventListener("click", async event => {
    const button = event.currentTarget;
    button.disabled = true;
    showFeedback("");
    const endpoint = otpPurpose === "email_verification"
      ? "/api/auth/send-verification-otp"
      : "/api/auth/forgot-password";
    try {
      const response = await postJson(endpoint, { email: otpEmail });
      showFeedback(response.detail, "success");
      startCountdown(response.expires_in_seconds || 480, response.resend_after_seconds || 60);
    } catch (error) {
      showFeedback(error.message);
      startCountdown(60, 60);
    }
  });

  otpCode.addEventListener("input", () => {
    otpCode.value = otpCode.value.replace(/\D/g, "").slice(0, 6);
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
    setFormBusy(form, true, "Saving password…");
    showFeedback("");
    try {
      const response = await postJson("/api/auth/reset-password", {
        password,
        confirm_password: form.elements.confirm_password.value,
      });
      document.getElementById("success-heading").textContent = "Password updated";
      document.getElementById("success-message").textContent = response.detail;
      showScreen("success");
      showFeedback(response.detail, "success");
    } catch (error) {
      showFeedback(error.message);
    } finally {
      setFormBusy(form, false);
    }
  });

  document.querySelectorAll('[data-screen-link="login"]').forEach(button => {
    button.addEventListener("click", () => {
      if (otpEmail) loginEmail.value = otpEmail;
      document.getElementById("login-password").value = "";
    });
  });

  if (configurationUnavailable) {
    showFeedback(expiredConfigurationNotice, "warning");
    loginForm.querySelectorAll("input, button").forEach(control => { control.disabled = true; });
  } else if (expiredConfigurationNotice) {
    showFeedback(expiredConfigurationNotice);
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
})();
