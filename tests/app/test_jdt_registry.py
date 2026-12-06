"""Focused checks for the real saved JDT roster and training-only profiles."""

from pathlib import Path

import joblib
import pandas as pd
import pytest

from src.app.jdt_registry import (
    DEFAULT_HISTORY_PATH,
    DEFAULT_MODEL_PATH,
    JdtDeveloperRegistry,
    JdtRegistryError,
    load_default_jdt_registry,
)


EXPECTED_ROSTER = frozenset(
    {
        "Adam_Kiezun@oti.com",
        "Andre_Weinand@oti.com",
        "Boris_Bokowski@ca.ibm.com",
        "Chris_McLaren@oti.com",
        "Claude_Knaus@oti.com",
        "Daniel_Megert@oti.com",
        "Darin_Swanson@oti.com",
        "Darin_Swanson@us.ibm.com",
        "Darin_Wright@ca.ibm.com",
        "Darin_Wright@oti.com",
        "Dirk_Baeumer@oti.com",
        "Erich_Gamma@oti.com",
        "Jerome_Lanneluc@oti.com",
        "Joe_Szurszewski@oti.com",
        "Joe_Szurszewski@us.ibm.com",
        "Kai-Uwe_Maetzel@oti.com",
        "Kent_Johnson@oti.com",
        "Knut_Radloff@oti.com",
        "Luc_Bourlier@oti.com",
        "Martin_Aeschlimann@oti.com",
        "Michael_Rennie@ca.ibm.com",
        "Nick_Edgar@oti.com",
        "Olivier_Thomann@ca.ibm.com",
        "Olivier_Thomann@oti.com",
        "Philippe_Mulet@oti.com",
        "TKW@zurich.ibm.com",
        "Thomas_Maeder@ch.ibm.com",
        "Tod_Creasey@ca.ibm.com",
        "Tod_Creasey@oti.com",
        "Tomasz.Zarna@pl.ibm.com",
        "adam_kiezun@ch.ibm.com",
        "aiproulx@ca.ibm.com",
        "andre_weinand@ch.ibm.com",
        "ayushman_jain@in.ibm.com",
        "beatmik@acm.org",
        "benno_baumgartner@ch.ibm.com",
        "bmuskalla@eclipsesource.com",
        "camle@us.ibm.com",
        "chris@tilts.net",
        "christof_marti@ch.ibm.com",
        "cwindatt@ca.ibm.com",
        "daniel.megert@eclipse.org",
        "daniel_megert@ch.ibm.com",
        "david_audel@fr.ibm.com",
        "deepak.azad@in.ibm.com",
        "dirk_baeumer@ch.ibm.com",
        "eclipse@tom.eicher.name",
        "eric_jodet@fr.ibm.com",
        "erich_gamma@ch.ibm.com",
        "felipe_heidrich@ca.ibm.com",
        "francisu@ieee.org",
        "frederic_fusier@fr.ibm.com",
        "jared-eclipse@mn.rr.com",
        "jaredburns@acm.org",
        "jarthana@in.ibm.com",
        "jennifer_thorsley@oti.com",
        "jerome_lanneluc@fr.ibm.com",
        "kai-uwe_maetzel@ch.ibm.com",
        "karsten_becker@ch.ibm.com",
        "kent_johnson@ca.ibm.com",
        "krbarnes@ca.ibm.com",
        "luc_bourlier@us.ibm.com",
        "markus_keller@ch.ibm.com",
        "martin_aeschlimann@ch.ibm.com",
        "maxime_daniel@fr.ibm.com",
        "mdelder@us.ibm.com",
        "mvm@ca.ibm.com",
        "nick_edgar@ca.ibm.com",
        "philippe_mulet@fr.ibm.com",
        "raksha.vasisht@in.ibm.com",
        "saff@mit.edu",
        "satyam.kandula@in.ibm.com",
        "simon_arsenault@ca.ibm.com",
        "srikanth_sankaran@in.ibm.com",
        "sxenos@ca.ibm.com",
        "tobias_widmer@ch.ibm.com",
        "tom_eicher@ch.ibm.com",
        "wharley@bea.com",
        "zx@us.ibm.com",
    }
)


def test_saved_phase4_roster_is_exactly_the_verified_79_developers():
    registry = load_default_jdt_registry()

    assert len(registry.candidate_developer_ids) == 79
    assert frozenset(registry.candidate_developer_ids) == EXPECTED_ROSTER
    assert set(registry.profiles) == EXPECTED_ROSTER


def test_saved_roster_matches_known_entry_training_history_and_profile_counts():
    registry = load_default_jdt_registry()
    artifact = joblib.load(DEFAULT_MODEL_PATH)
    history = pd.read_csv(DEFAULT_HISTORY_PATH, keep_default_na=False)

    assert set(artifact["candidate_developer_ids"]) == set(registry.candidate_developer_ids)
    assert set(history["developer_id"]) == set(registry.candidate_developer_ids)
    assert set(history["label_type"]) == {"known_entry"}
    assert registry.training_history_rows == len(history)
    assert sum(profile.verified_assignment_count for profile in registry.profiles.values()) == len(history)

    for developer_id, profile in registry.profiles.items():
        developer_rows = history.loc[history["developer_id"].eq(developer_id)]
        assert profile.verified_assignment_count == len(developer_rows)
        assert sum(profile.component_assignment_counts.values()) == len(developer_rows)
        assert set(profile.component_assignment_counts) == set(developer_rows["component"])
        assert profile.first_assignment_time <= profile.last_assignment_time
        assert not hasattr(profile, "name")


def test_registry_rejects_mismatch_between_phase4_roster_and_verified_history():
    artifact = joblib.load(DEFAULT_MODEL_PATH)
    history = pd.read_csv(DEFAULT_HISTORY_PATH, keep_default_na=False)
    mismatched = dict(artifact)
    mismatched["candidate_developer_ids"] = artifact["candidate_developer_ids"][:-1]

    with pytest.raises(JdtRegistryError, match="roster and verified training-history IDs differ"):
        JdtDeveloperRegistry.from_resources(
            mismatched, history, expected_roster_size=78
        )


def test_registry_sources_are_the_saved_model_and_training_split_only():
    assert DEFAULT_MODEL_PATH == Path("models/jdt_phase4/combined_linear_svm.joblib").resolve()
    assert DEFAULT_HISTORY_PATH == Path("data/processed/jdt_known_entry_train.csv").resolve()
