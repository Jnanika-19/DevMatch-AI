from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
LOGIN_TEMPLATE = PROJECT_ROOT / "frontend" / "public" / "login.html"


def test_login_template_renders_required_sign_in_elements():
    html = LOGIN_TEMPLATE.read_text(encoding="utf-8")
    script = (PROJECT_ROOT / "frontend" / "public" / "login.js").read_text(encoding="utf-8")

    assert 'action="/login"' in html
    assert 'name="email"' in html
    assert 'name="password"' in html
    assert 'aria-label="Show password"' in html
    assert 'aria-controls="login-password"' in html
    assert 'aria-pressed="false"' in html
    assert "Forgot password?" in html
    assert "Create account" in html
    assert 'data-screen="otp"' in html
    assert 'data-screen="reset"' in html
    assert 'type="submit"' in html
    assert "Sign in" in html
    assert "Match every bug to the right developer." in html
    assert "Ranked recommendations, each with the evidence behind it." in html
    assert 'href="/auth/google/login"' in html
    assert "Continue with Google" in html
    assert 'class="google-mark"' in html
    assert 'role="alert"' in html
    assert "DEVMATCH_ADMIN_PASSWORD_HASH" not in html
    assert "DEVMATCH_SESSION_SECRET" not in html
    assert "/api/auth/register" in script
    assert "/api/auth/verify-email-otp" in script
    assert "/api/auth/forgot-password" in script
    assert "/api/auth/reset-password" in script
    assert "demo-mode-notice" not in html
    assert "Demo mode" not in html
