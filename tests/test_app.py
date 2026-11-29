"""Test de fumée du dashboard : chaque page s'exécute sans erreur (streamlit.testing)."""
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from src.config import RESULTATS_PARQUET

APP = str(Path(__file__).resolve().parent.parent / "dashboard" / "app.py")


def _lancer(page=None):
    at = AppTest.from_file(APP, default_timeout=120)
    at.run()
    if page:
        at.sidebar.radio[0].set_value(page).run()
    return at


def test_message_clair_si_resultats_absents():
    if RESULTATS_PARQUET.exists():
        pytest.skip("résultats présents : cas couvert par les tests des pages")
    at = _lancer()
    assert not at.exception
    assert "python -m src.models.fusion" in at.error[0].value


@pytest.mark.skipif(not RESULTATS_PARQUET.exists(), reason="lancer d'abord python -m src.models.fusion")
@pytest.mark.parametrize("page", ["Flotte", "Véhicule", "Session", "Validation"])
def test_chaque_page_s_affiche(page):
    at = _lancer(page)
    assert not at.exception, [e.message for e in at.exception]
    assert at.title[0].value