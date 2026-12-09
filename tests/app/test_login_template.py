from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
LOGIN_TEMPLATE = PROJECT_ROOT / "frontend" / "public" / "login.html"
LOGIN_SCRIPT = PROJECT_ROOT / "frontend" / "public" / "login.js"


def test_login_template_preserves_auth_screens_without_otp_controls():
    html = LOGIN_TEMPLATE.read_text(encoding="utf-8")
    script = LOGIN_SCRIPT.read_text(encoding="utf-8")

    assert 'id="login-form"' in html
    assert 'action="/login"' in html
    assert 'name="email"' in html
    assert 'name="password"' in html
    assert 'aria-label="Show password"' in html
    assert 'aria-controls="login-password"' in html
    assert 'aria-pressed="false"' in html
    assert 'href="/auth/google/login"' in html
    assert "Continue with Google" in html
    assert 'class="google-mark"' in html
    assert 'id="register-form"' in html
    assert 'id="forgot-form"' in html
    assert 'role="alert"' in html
    assert "DEVMATCH_ADMIN_PASSWORD_HASH" not in html
    assert "DEVMATCH_SESSION_SECRET" not in html
    assert "Match every bug to the right developer." in html
    assert "Ranked recommendations, each with the evidence behind it." in html
    assert "demo-mode-notice" not in html
    assert "Demo mode" not in html

    for otp_control in (
        'data-screen="otp"',
        'id="otp-form"',
        'id="otp-code"',
        'id="resend-otp"',
        'id="otp-countdown"',
        'autocomplete="one-time-code"',
    ):
        assert otp_control not in html

    for obsolete_endpoint in (
        '"/api/auth/send-verification-otp"',
        '"/api/auth/verify-email-otp"',
        '"/api/auth/verify-reset-otp"',
        '"/api/auth/reset-password"',
    ):
        assert obsolete_endpoint not in script


def test_login_script_handles_email_link_fragments_safely():
    script = LOGIN_SCRIPT.read_text(encoding="utf-8")
    assert "/api/auth/verify-email-link" in script
    assert "/api/auth/reset-password-link" in script

    handler_start = script.index("async function handleAuthLinkFragment()")
    handler_end = script.index("handleAuthLinkFragment();", handler_start)
    handler = script[handler_start:handler_end]

    assert 'window.location.hash' in handler
    assert '"verify-email"' in handler
    assert '"reset-password"' in handler
    replace_fragment = handler.index("window.history.replaceState")
    verify_request = handler.index('postJson("/api/auth/verify-email-link"')
    reset_token_capture = handler.index("resetToken = token")
    assert replace_fragment < verify_request
    assert replace_fragment < reset_token_capture

    reset_request = script.split(
        'postJson("/api/auth/reset-password-link",',
        1,
    )[1].split("});", 1)[0]
    assert "token: resetToken" in reset_request
    assert "password," in reset_request
    assert "confirm_password:" in reset_request
