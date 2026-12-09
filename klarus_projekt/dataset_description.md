# Dataset Description: UCI Student Performance

## 1. Overview
The **Student Performance Dataset** (sourced from the UCI Machine Learning Repository) evaluates student achievement in secondary education across two Portuguese schools: Gabriel Pereira (GP) and Mousinho da Silveira (MS). The dataset includes demographic, social, school-related, and academic attributes collected through school reports and questionnaires.

* **Primary Tasks:** Regression (predicting `G3`), Classification (Pass/Fail binary, or 5-level grade classification).
* **Data Format:** CSV (Semicolon-separated `;`).
* **Source Files:**
  * `student-mat.csv`: Performance in Mathematics (`395` instances, `33` columns).
  * `student-por.csv`: Performance in Portuguese language (`649` instances, `33` columns).

---

## 2. Target Variables & Modeling Context
* **`G3` (Target Variable):** Final grade issued at the 3rd period (Integer range: `0` to `20`).
* **Intermediate Grades (`G1`, `G2`):** First and second period grades (Range: `0` to `20`).
* **Leakage / Modeling Note:** `G1` and `G2` strongly correlate with `G3`. Depending on the task objective:
  * **Full Predictive Modeling:** Exclude `G1` and `G2` to predict final outcomes without prior period marks.
  * **Sequential Tracking:** Include `G1` and `G2` for time-series / progress tracking models.

---

## 3. Schema & Feature Definitions

### Demographic & Family Background
| Feature Name | Data Type | Categories / Values | Description |
| :--- | :--- | :--- | :--- |
| `school` | String | `'GP'`, `'MS'` | Student's school |
| `sex` | String | `'F'`, `'M'` | Student's sex |
| `age` | Integer | `15` to `22` | Student's age |
| `address` | String | `'U'` (urban), `'R'` (rural) | Student's home address type |
| `famsize` | String | `'LE3'` ($\le 3$), `'GT3'` ($> 3$) | Family size |
| `Pstatus` | String | `'T'` (together), `'A'` (apart) | Parent's cohabitation status |
| `Medu` | Integer | `0` (none), `1` (primary), `2` (5th-9th), `3` (secondary), `4` (higher) | Mother's education level |
| `Fedu` | Integer | `0` (none), `1` (primary), `2` (5th-9th), `3` (secondary), `4` (higher) | Father's education level |
| `Mjob` | String | `'teacher'`, `'health'`, `'services'`, `'at_home'`, `'other'` | Mother's job |
| `Fjob` | String | `'teacher'`, `'health'`, `'services'`, `'at_home'`, `'other'` | Father's job |
| `guardian` | String | `'mother'`, `'father'`, `'other'` | Student's guardian |

### Academic & School-Related Features
| Feature Name | Data Type | Categories / Values | Description |
| :--- | :--- | :--- | :--- |
| `reason` | String | `'home'`, `'reputation'`, `'course'`, `'other'` | Reason to choose this school |
| `traveltime` | Integer | `1` ($< 15$ min), `2` ($15$-$30$ min), `3` ($30$-$60$ min), `4` ($> 1$ hour) | Home-to-school travel time |
| `studytime` | Integer | `1` ($< 2$ hrs), `2` ($2$-$5$ hrs), `3` ($5$-$10$ hrs), `4` ($> 10$ hrs) | Weekly study time |
| `failures` | Integer | `0 \le n < 3`, otherwise `4` | Number of past class failures |
| `schoolsup` | String | `'yes'`, `'no'` | Extra educational support |
| `famsup` | String | `'yes'`, `'no'` | Family educational support |
| `paid` | String | `'yes'`, `'no'` | Extra paid classes within subject |
| `activities` | String | `'yes'`, `'no'` | Extra-curricular activities |
| `nursery` | String | `'yes'`, `'no'` | Attended nursery school |
| `higher` | String | `'yes'`, `'no'` | Wants to take higher education |
| `absences` | Integer | `0` to `93` | Number of school absences |

### Personal & Social Factors
| Feature Name | Data Type | Scale / Values | Description |
| :--- | :--- | :--- | :--- |
| `internet` | String | `'yes'`, `'no'` | Internet access at home |
| `romantic` | String | `'yes'`, `'no'` | With a romantic relationship |
| `famrel` | Integer | `1` (very bad) to `5` (excellent) | Quality of family relationships |
| `freetime` | Integer | `1` (very low) to `5` (very high) | Free time after school |
| `goout` | Integer | `1` (very low) to `5` (very high) | Going out with friends |
| `Dalc` | Integer | `1` (very low) to `5` (very high) | Workday alcohol consumption |
| `Walc` | Integer | `1` (very low) to `5` (very high) | Weekend alcohol consumption |
| `health` | Integer | `1` (very bad) to `5` (very good) | Current health status |

### Target Performance Grades
| Feature Name | Data Type | Range | Description |
| :--- | :--- | :--- | :--- |
| `G1` | Integer | `0` to `20` | First period grade |
| `G2` | Integer | `0` to `20` | Second period grade |
| `G3` | Integer | `0` to `20` | Final grade (Target) |

---

## 4. Preprocessing Instructions for Autonomous Agents

1. **Delimiter Handling:** Ensure data loading utilities (e.g., `pandas.read_csv`) use `;` as the delimiter:
   ```python
   df = pd.read_csv("student-mat.csv", sep=";")
   ```
2. **Missing Values:** No explicit `NaN` values are present in the default dataset, but schema validation against expected ranges is recommended.
3. **Encoding Categorical Features:**
   * **Binary Features (`yes`/`no`, `F`/`M`, `U`/`R`, `GP`/`MS`, `LE3`/`GT3`, `T`/`A`):** Convert via Label Encoding or Binary Map ($0/1$).
   * **Nominal Features (`Mjob`, `Fjob`, `reason`, `guardian`):** Use One-Hot Encoding (`pd.get_dummies` or `OneHotEncoder`).
   * **Ordinal Features (`Medu`, `Fedu`, `traveltime`, `studytime`, `famrel`, `freetime`, `goout`, `Dalc`, `Walc`, `health`):** Retain numerical order as ordinal variables.
4. **Data Merging Notice:** Some students appear in both `student-mat.csv` and `student-por.csv`. They can be joined using the key attributes:
   `["school", "sex", "age", "address", "famsize", "Pstatus", "Medu", "Fedu", "Mjob", "Fjob", "reason", "nursery", "internet"]`.