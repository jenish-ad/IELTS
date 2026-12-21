from app.config import REPO_ROOT, Settings


def test_no_phonemes_environment_by_default():
    assert Settings(_env_file=None).phonemes_environment() == {}


def test_relative_paths_are_from_the_repository_root(tmp_path):
    settings = Settings(_env_file=None, phonemes_phone_model="data/x/checkpoint", phonemes_weights_dir=str(tmp_path))
    assert settings.phonemes_environment() == {
        "PHONEMES_PHONE_MODEL": str(REPO_ROOT / "data/x/checkpoint"),
        "PHONEMES_WEIGHTS_DIR": str(tmp_path),
    }
