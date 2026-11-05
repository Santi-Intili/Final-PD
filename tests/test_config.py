from src.config import load_config, resolve_home


def test_env_var_overrides_repo_root(monkeypatch, tmp_path):
    monkeypatch.setenv("FINAL_PD_HOME", str(tmp_path))
    assert resolve_home() == tmp_path
    assert load_config().raw == tmp_path / "data/raw/tiktok_10m"


def test_dotenv_is_used_without_env_var(monkeypatch, tmp_path):
    monkeypatch.delenv("FINAL_PD_HOME", raising=False)
    (tmp_path / ".env").write_text('# nota\nFINAL_PD_HOME="D:/datos"\n', encoding="utf-8")
    assert resolve_home(tmp_path).as_posix() == "D:/datos"


def test_repo_root_is_the_default(monkeypatch, tmp_path):
    monkeypatch.delenv("FINAL_PD_HOME", raising=False)
    assert resolve_home(tmp_path) == tmp_path
