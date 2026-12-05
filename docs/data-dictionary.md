# Dataset dictionary

## File overview

The file `data/cancer_des_poumons.csv` contains 309 records and 15 columns.
Inspection of the raw file finds three missing cells (two in `SMOKING`, one in
`CHRONIC DISEASE`) and 33 exact duplicate rows. The dataset is included in
this repository. Its original source citation and license are not documented;
verify them before further redistribution.

The repository does not include the dataset's source citation, license, or
authoritative codebook. The descriptions below reflect column names only;
confirm the dataset documentation before interpreting or redistributing it.

## Fields

| Column | Description based on the name | Values in this file |
|---|---|---|
| `GENDER` | Gender category | `F`, `M` |
| `AGE` | Recorded age | Numeric |
| `SMOKING` | Smoking-related field | `1`, `2`; includes missing values |
| `YELLOW_FINGERS` | Yellow-fingers field | `1`, `2` |
| `ANXIETY` | Anxiety field | `1`, `2` |
| `PEER_PRESSURE` | Peer-pressure field | `1`, `2` |
| `CHRONIC DISEASE` | Chronic-disease field | `1`, `2`; includes missing values |
| `FATIGUE` | Fatigue field | `1`, `2` |
| `ALLERGY` | Allergy field | `1`, `2` |
| `WHEEZING` | Wheezing field | `1`, `2` |
| `ALCOHOL CONSUMING` | Alcohol-consumption field | `1`, `2` |
| `COUGHING` | Coughing field | `1`, `2` |
| `SHORTNESS OF BREATH` | Shortness-of-breath field | `1`, `2` |
| `SWALLOWING DIFFICULTY` | Swallowing-difficulty field | `1`, `2` |
| `CHEST PAIN` | Chest-pain field | `1`, `2` |

### Interpreting coded fields

The repository does not specify whether code `1` means “yes” or “no” (or what
code `2` means) for the symptom and behavior fields. Do not assign those
labels based solely on the numeric values. `AGE` is described by its column
name; its unit and collection method should also be confirmed with the source.

## Important limitations

- There is no diagnosis, outcome, or target column in this file.
- The data source, collection method, population, and license are not
  documented in the repository.
- Repeated rows and missing values are present in the raw data.
- The dataset and the project's derived clusters are not suitable for
  diagnosing or predicting an individual's health.
