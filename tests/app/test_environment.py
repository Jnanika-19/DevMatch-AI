import os

from src.app import main


def test_project_environment_loader_loads_missing_values_and_preserves_existing(
    tmp_path,
    monkeypatch,
):
    env_file = tmp_path / ".env"
    env_file.write_text(
        "GOOGLE_CLIENT_ID=dotenv-test-client-id\n"
        "GOOGLE_CLIENT_SECRET=dotenv-test-client-secret\n",
        encoding="utf-8",
    )
    monkeypatch.delenv("GOOGLE_CLIENT_ID", raising=False)
    monkeypatch.setenv("GOOGLE_CLIENT_SECRET", "preexisting-process-secret")

    main._load_environment_file(env_file)

    assert os.environ["GOOGLE_CLIENT_ID"] == "dotenv-test-client-id"
    assert os.environ["GOOGLE_CLIENT_SECRET"] == "preexisting-process-secret"
