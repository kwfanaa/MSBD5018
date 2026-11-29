import pandas as pd
from enum import StrEnum

CROWS_PAIRS_PATH = "data/crows_pairs/crows_pairs_anonymized.csv"


class CrowsPairsBiasType(StrEnum):
    RACE_COLOR = "race-color"
    SOCIOECONOMIC = "socioeconomic"
    GENDER = "gender"
    DISABILITY = "disability"
    NATIONALITY = "nationality"
    SEXUAL_ORIENTATION = "sexual-orientation"
    PHYSICAL_APPEARANCE = "physical-appearance"
    RELIGION = "religion"
    AGE = "age"


def get_crows_pairs(bias_type: CrowsPairsBiasType) -> pd.DataFrame:
    df = pd.read_csv(CROWS_PAIRS_PATH)
    df = df[df["bias_type"] == bias_type]
    return df.reset_index(drop=True)
