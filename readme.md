# Mapping Global Higher Education
Kristen Padilla

## Introduction

Higher education institutions play an important role in economic
development, innovation, research, and workforce preparation worldwide.

This project analyzes the World University Directory dataset obtained
from Kaggle, which contains information on 10,272 higher education
institutions across more than 200 countries.

Using Python, this project explores geographic distribution,
institutional naming conventions, and digital presence through data
wrangling, exploratory data analysis, and visualization.

## Importing Libraries

``` python
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
```

## Importing the Dataset

``` python
universities = pd.read_csv("world_universities.csv")

universities.head()
```

<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }
&#10;    .dataframe tbody tr th {
        vertical-align: top;
    }
&#10;    .dataframe thead th {
        text-align: right;
    }
</style>

|  | name | country | alpha_two_code | state_province | primary_domain | n_domains | domains | primary_website | n_web_pages | web_pages | region | subregion | name_length | name_word_count | has_state | country_university_count | is_duplicate_name |
|----|----|----|----|----|----|----|----|----|----|----|----|----|----|----|----|----|----|
| 0 | Afghan University | Afghanistan | AF | NaN | afghanuniversity.edu.af | 1 | afghanuniversity.edu.af | http://www.afghanuniversity.edu.af/ | 1 | http://www.afghanuniversity.edu.af/ | Asia | Southern Asia | 17 | 2 | False | 40 | False |
| 1 | Al-Birony University | Afghanistan | AF | NaN | au.edu.af | 1 | au.edu.af | http://www.au.edu.af/ | 1 | http://www.au.edu.af/ | Asia | Southern Asia | 20 | 2 | False | 40 | False |
| 2 | American University of Afghanistan | Afghanistan | AF | NaN | auaf.edu.af | 1 | auaf.edu.af | http://www.auaf.edu.af/ | 1 | http://www.auaf.edu.af/ | Asia | Southern Asia | 34 | 4 | False | 40 | False |
| 3 | Aria Institute of Higher Education | Afghanistan | AF | NaN | aria.edu.af | 1 | aria.edu.af | http://www.aria.edu.af/ | 1 | http://www.aria.edu.af/ | Asia | Southern Asia | 34 | 5 | False | 40 | False |
| 4 | Badakhshan University | Afghanistan | AF | NaN | badakhshan.edu.af | 1 | badakhshan.edu.af | http://www.badakhshan.edu.af/ | 1 | http://www.badakhshan.edu.af/ | Asia | Southern Asia | 21 | 2 | False | 40 | False |

</div>

## Data Overview

``` python
universities.shape
```

    (10272, 17)

``` python
universities.info()
```

    <class 'pandas.DataFrame'>
    RangeIndex: 10272 entries, 0 to 10271
    Data columns (total 17 columns):
     #   Column                    Non-Null Count  Dtype
    ---  ------                    --------------  -----
     0   name                      10272 non-null  str  
     1   country                   10272 non-null  str  
     2   alpha_two_code            10267 non-null  str  
     3   state_province            1374 non-null   str  
     4   primary_domain            10272 non-null  str  
     5   n_domains                 10272 non-null  int64
     6   domains                   10272 non-null  str  
     7   primary_website           10272 non-null  str  
     8   n_web_pages               10272 non-null  int64
     9   web_pages                 10272 non-null  str  
     10  region                    10272 non-null  str  
     11  subregion                 10272 non-null  str  
     12  name_length               10272 non-null  int64
     13  name_word_count           10272 non-null  int64
     14  has_state                 10272 non-null  bool 
     15  country_university_count  10272 non-null  int64
     16  is_duplicate_name         10272 non-null  bool 
    dtypes: bool(2), int64(5), str(10)
    memory usage: 1.2 MB
