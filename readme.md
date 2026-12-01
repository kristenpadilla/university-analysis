# Mapping Global Higher Education: A Data-Driven Strategy for International University Outreach
Kristen Padilla

## Introduction

As higher education becomes increasingly interconnected, universities,
research organizations, and educational technology companies seek to
expand their international partnerships. However, identifying potential
institutional partners across thousands of universities worldwide can be
a challenging and time-consuming process. Organizations with limited
resources must determine which geographic markets to prioritize and how
to efficiently identify institutions that align with their objectives.

This project analyzes the World University Directory dataset obtained
from Kaggle, which contains information on 10,272 higher education
institutions across more than 200 countries. The dataset includes
institutional names, geographic locations, website domains, and other
institutional characteristics.

Using Python, this project applies data cleaning, data transformation,
feature engineering, and exploratory data analysis to examine geographic
distribution, institutional domain conventions, and potential areas of
academic specialization.

The primary objective is to develop a data-driven international
university outreach strategy that helps organizations identify potential
institutional partners, prioritize geographic markets, and allocate
outreach resources more effectively.

### Research Questions

1.  Which countries offer the largest pools of potential university
    partners?
2.  Which geographic regions and subregions should be considered for
    international outreach?
3.  How do institutional website domain conventions vary across
    countries?
4.  Where are potential technology, engineering, business, and medical
    institutions concentrated based on their names?
5.  Which geographic markets should organizations prioritize for
    international university outreach based on the analytical findings?

## Importing Libraries

The following Python libraries are imported to support the data
analysis. Pandas is used for data manipulation, cleaning, and
transformation, while NumPy supports numerical operations. Matplotlib
and Seaborn are used to create visualizations that help identify and
communicate patterns within the dataset.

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

The dataset contains 10,272 observations and 17 variables. Each
observation represents a higher education institution, while the
variables describe its geographic location, institutional
characteristics, website information, and naming features.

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

The dataset contains 10 string variables, five integer variables, and
two Boolean variables. Most variables are complete, with missing values
appearing only in the `alpha_two_code` and `state_province` columns.
These missing values will be examined further during the data cleaning
process.

## Data Cleaning

Before conducting exploratory data analysis, the dataset must be
evaluated for missing values, duplicate observations, and potential
inconsistencies. This process helps ensure that the data is appropriate
for the subsequent analysis.

### Missing Values

The following code identifies the number of missing values in each
column and calculates the percentage of missing observations.

``` python
missing_values = pd.DataFrame({
    "Missing Count": universities.isna().sum(),
    "Missing Percentage": universities.isna().mean() * 100
})

missing_values = missing_values.sort_values(
    "Missing Percentage", ascending=False
)

print(missing_values.round(2))
```

                              Missing Count  Missing Percentage
    state_province                     8898               86.62
    alpha_two_code                        5                0.05
    name                                  0                0.00
    region                                0                0.00
    country_university_count              0                0.00
    has_state                             0                0.00
    name_word_count                       0                0.00
    name_length                           0                0.00
    subregion                             0                0.00
    n_web_pages                           0                0.00
    web_pages                             0                0.00
    country                               0                0.00
    primary_website                       0                0.00
    domains                               0                0.00
    n_domains                             0                0.00
    primary_domain                        0                0.00
    is_duplicate_name                     0                0.00

The results show that only two of the 17 variables contain missing
values. The `state_province` variable contains 8,898 missing values,
representing 86.62% of the dataset. The `alpha_two_code` variable
contains five missing values, representing 0.05% of the dataset.

Since state and province information is not consistently recorded across
countries, removing these observations would result in a substantial
loss of data. Therefore, these observations will be retained. The
missing country codes will be examined further to determine whether they
can be recovered using the available country information.

### Investigating Missing Country Codes

To better understand the missing country codes, the dataset is filtered
to identify the institutions and countries associated with missing
values in the `alpha_two_code` column.

``` python
missing_codes = universities[
    universities["alpha_two_code"].isna()
]

print(missing_codes[["name", "country", "alpha_two_code"]])
```

                                            name  country alpha_two_code
    5308                Ilsa Independent College  Namibia            NaN
    5309     Institute of Information Technology  Namibia            NaN
    5310  International University of Management  Namibia            NaN
    5311                  Polytechnic of Namibia  Namibia            NaN
    5312                   University of Namibia  Namibia            NaN

The results reveal that all five missing country codes correspond to
institutions located in Namibia. Namibia’s official two-letter country
code is “NA,” which pandas interprets as a missing value by default when
importing CSV files. This suggests that the missing values may be the
result of a data import issue rather than incomplete information in the
original dataset. Since the country names are available, the missing
country codes can be corrected without removing any observations.

### Correcting Missing Country Codes

The `loc` function is used to replace missing country codes for
institutions located in Namibia with the appropriate country code, “NA.”

``` python
universities.loc[
    (universities["country"] == "Namibia") &
    (universities["alpha_two_code"].isna()),
    "alpha_two_code"
] = "NA"
```

### Verifying Country Code Corrections

After correcting the missing country codes, the number of remaining
missing values in the column is calculated to verify that the correction
was successful.

``` python
print("Remaining missing country codes:",
      universities["alpha_two_code"].isna().sum())
```

    Remaining missing country codes: 0

After correcting the country codes for Namibia, no missing values remain
in the `alpha_two_code` column. This correction improves the
completeness of the dataset while preserving all 10,272 original
observations. Missing values in the `state_province` column will be
retained because they are not essential to the primary research
questions.

### Duplicate Observations

Duplicate observations can distort the results of an analysis by
counting the same institution more than once. The duplicated() function
is used to identify completely identical rows within the dataset.

``` python
duplicate_count = universities.duplicated().sum()

print("Number of duplicate rows:", duplicate_count)
```

    Number of duplicate rows: 0

The results indicate that there are no completely identical rows within
the dataset. Therefore, no observations need to be removed during this
stage of the data cleaning process.

### Standardizing Text Variables

Text variables are standardized by removing unnecessary leading and
trailing whitespace. Institutional domains are also converted to
lowercase to ensure consistency when analyzing website naming patterns.

``` python
text_columns = ["name", "country", "region",
                "subregion", "primary_domain"]

for column in text_columns:
    universities[column] = universities[column].str.strip()

universities["primary_domain"] = (
    universities["primary_domain"].str.lower()
)

print(universities[text_columns].head().to_string())
```

                                     name      country region      subregion           primary_domain
    0                   Afghan University  Afghanistan   Asia  Southern Asia  afghanuniversity.edu.af
    1                Al-Birony University  Afghanistan   Asia  Southern Asia                au.edu.af
    2  American University of Afghanistan  Afghanistan   Asia  Southern Asia              auaf.edu.af
    3  Aria Institute of Higher Education  Afghanistan   Asia  Southern Asia              aria.edu.af
    4               Badakhshan University  Afghanistan   Asia  Southern Asia        badakhshan.edu.af

The data cleaning process identified and corrected missing country
codes, examined duplicate observations, and standardized text variables.
No completely identical rows were identified, and all 10,272 original
observations were retained. Missing state and province information was
preserved because it is not essential to the primary research questions.

These steps improve the consistency and completeness of the dataset and
prepare it for further transformation and exploratory analysis.

## Data Transformation

To support further analysis, additional variables are created using
existing information within the dataset. These transformations allow for
more detailed comparisons across institutions, countries, and geographic
regions.

### Digital Presence

A digital presence variable is created by combining the number of
institutional domains and listed web pages. This variable provides a
simple measure of the digital footprint recorded for each institution.

``` python
universities["digital_presence"] = (
    universities["n_domains"] +
    universities["n_web_pages"]
)

print(universities[["name", "n_domains",
                    "n_web_pages",
                    "digital_presence"]].head().to_string())
```

                                     name  n_domains  n_web_pages  digital_presence
    0                   Afghan University          1            1                 2
    1                Al-Birony University          1            1                 2
    2  American University of Afghanistan          1            1                 2
    3  Aria Institute of Higher Education          1            1                 2
    4               Badakhshan University          1            1                 2

The newly created `digital_presence` variable combines the number of
institutional domains and listed web pages into a single numerical
measure. In the first five observations, each institution has one domain
and one listed web page, resulting in a digital presence score of two.
This variable will be used in subsequent research questions to compare
the recorded digital presence of universities across countries and
geographic regions.

## Exploratory Data Analysis

### Research Question 1: Which countries have the largest number of universities represented in the dataset?

Understanding the geographic distribution of higher education
institutions provides insight into how universities are represented
across different countries. Identifying countries with the largest
number of institutions also helps establish a foundation for further
comparisons of geographic distribution and institutional
characteristics.

To answer this question, the dataset is grouped by country, and the
number of institutions in each country is calculated. The results are
sorted in descending order to identify the top 15 countries.

``` python
country_counts = (
    universities.groupby("country")
    .size()
    .sort_values(ascending=False)
    .head(15)
)

print(country_counts)
```

    country
    United States         2353
    Japan                  572
    India                  477
    China                  399
    Germany                321
    Russian Federation     308
    France                 294
    Korea, Republic of     244
    Indonesia              197
    United Kingdom         193
    Iran                   193
    Turkiye                188
    Brazil                 187
    Mexico                 166
    Canada                 159
    dtype: int64

The results indicate that the United States has the largest number of
higher education institutions represented in the dataset, with 2,353
universities. Japan ranks second with 572 institutions, followed by
India with 477 and China with 399. The United States has more than four
times the number of institutions represented in Japan, highlighting a
substantial difference in geographic representation. However, this
disparity may also reflect differences in data collection and coverage
rather than the actual distribution of universities worldwide.

To better illustrate the differences between countries, a horizontal bar
chart is created to compare the 15 countries with the largest number of
institutions represented in the dataset.

``` python
plt.figure(figsize=(10, 7))

ax = country_counts.sort_values().plot(
    kind="barh",
    color="#0C2340"
)

ax.bar_label(ax.containers[0], padding=5)

plt.title("Top 15 Countries by Number of Universities",
          fontsize=15, fontweight="bold")

plt.xlabel("Number of Universities")
plt.ylabel("Country")
plt.xlim(0, country_counts.max() * 1.15)
plt.tight_layout()
plt.show()
```

![](readme_files/figure-commonmark/cell-14-output-1.png)

### Research Question 2: How are universities distributed across geographic regions and subregions?

While the previous research question examined the distribution of
universities across individual countries, this question focuses on
broader geographic patterns. Examining regional and subregional
distributions provides a better understanding of the geographic
concentration of higher education institutions represented in the
dataset.

The analysis compares the number and percentage of institutions across
geographic regions and identifies which subregions have the greatest
representation.

To identify potential regional markets for international university
outreach, the dataset is grouped by geographic region. The total number
of institutions and their percentage of the overall dataset are
calculated to compare regional representation.

``` python
region_summary = (
    universities.groupby("region")
    .size()
    .reset_index(name="university_count")
)

region_summary["percentage"] = (
    region_summary["university_count"] / len(universities)
) * 100

region_summary = region_summary.sort_values(
    "university_count", ascending=False
)

print(region_summary.round(2).to_string(index=False))
```

      region  university_count  percentage
    Americas              3573       34.78
        Asia              3571       34.76
      Europe              2413       23.49
      Africa               630        6.13
     Oceania                85        0.83

To better understand the geographic distribution of universities, a bar
chart is created to compare the number of institutions across regions.
This visualization helps identify which geographic markets have the
largest pools of potential institutional partners.

``` python
plt.figure(figsize=(10, 5))

plt.bar(
    region_summary["region"],
    region_summary["university_count"],
    color="#0C2340"
)

plt.title("Distribution of Universities by Region")
plt.xlabel("Region")
plt.ylabel("Number of Universities")
plt.xticks(rotation=45)
plt.tight_layout()
plt.show()
```

![](readme_files/figure-commonmark/cell-16-output-1.png)

The results indicate that the Americas and Asia have the largest number
of higher education institutions represented in the dataset, with
approximately 3,500 institutions each. Europe follows with approximately
2,400 institutions, while Africa and Oceania have substantially lower
representation.

From an international outreach perspective, the Americas, Asia, and
Europe offer the largest pools of potential institutional partners.
Organizations with limited outreach resources could initially prioritize
these regions to reach a larger number of institutions. However, the
lower representation of Africa and Oceania may reflect limitations in
dataset coverage rather than a lack of partnership opportunities.

These findings provide a preliminary foundation for developing a
regional outreach strategy.

#### Subregional Distribution

To develop a more targeted international outreach strategy, the analysis
is expanded to examine geographic subregions. Grouping institutions by
both region and subregion allows organizations to identify more specific
geographic markets with large pools of potential institutional partners.

``` python
subregion_summary = (
    universities.groupby(["region", "subregion"])
    .size()
    .reset_index(name="university_count")
    .sort_values("university_count", ascending=False)
)

print(subregion_summary.to_string(index=False))
```

      region                 subregion  university_count
    Americas             North America              2680
        Asia              Eastern Asia              1332
        Asia             Southern Asia               975
      Europe            Western Europe               793
    Americas             South America               681
        Asia        South-Eastern Asia               643
        Asia              Western Asia               552
      Europe            Eastern Europe               429
      Europe           Northern Europe               413
      Europe           Southern Europe               315
      Europe            Central Europe               291
      Africa            Eastern Africa               198
      Africa            Western Africa               181
      Europe          Southeast Europe               172
      Africa           Northern Africa               171
    Americas           Central America               116
    Americas                 Caribbean                96
     Oceania Australia and New Zealand                71
        Asia              Central Asia                69
      Africa           Southern Africa                45
      Africa             Middle Africa                35
     Oceania                 Melanesia                10
     Oceania                 Polynesia                 3
     Oceania                Micronesia                 1

The subregional analysis reveals that North America has the largest
number of institutions represented in the dataset, followed by Eastern
Asia, Southern Asia, Western Europe, and South America.

From an international outreach perspective, these subregions provide
large pools of potential institutional partners. Rather than targeting
entire continents, organizations could develop more focused outreach
campaigns for specific subregions. This approach could support more
efficient resource allocation and allow organizations to tailor their
outreach strategies to different geographic markets.

To visualize the differences in subregional representation, a horizontal
bar chart is created to compare the ten subregions with the largest
number of institutions.

``` python
top_subregions = subregion_summary.head(10)

plt.figure(figsize=(10, 6))

plt.barh(
    top_subregions["subregion"],
    top_subregions["university_count"],
    color="#0C2340"
)

plt.gca().invert_yaxis()
plt.title("Top 10 Subregions by University Count")
plt.xlabel("Number of Universities")
plt.ylabel("Subregion")
plt.tight_layout()
plt.show()
```

![](readme_files/figure-commonmark/cell-18-output-1.png)

The visualization reveals a substantial difference in institutional
representation across geographic subregions. North America has the
largest number of institutions, with approximately 2,680 universities,
followed by Eastern Asia with approximately 1,330 and Southern Asia with
approximately 980. Western Europe and South America also have
considerable representation within the dataset.

From an international outreach perspective, these findings suggest that
North America, Eastern Asia, and Southern Asia could serve as initial
priority markets because of their large pools of potential institutional
partners. Organizations could develop targeted regional campaigns rather
than distributing outreach resources equally across all geographic
areas.

However, differences in institutional representation may also reflect
geographic coverage bias within the dataset. Therefore, university
counts should be considered alongside other institutional
characteristics when determining outreach priorities.

### Research Question 3: How do institutional website domain conventions vary across countries?

Understanding institutional domain conventions can help organizations
identify potential university partners and develop more efficient
international outreach strategies. Since universities across different
countries use different domain extensions, analyzing these patterns can
support institutional identification and improve the organization of
outreach databases.

To examine institutional domain conventions more accurately, domain
suffixes are extracted while preserving common academic extensions such
as edu.au, edu.cn, and ac.uk. This prevents country-specific academic
domain structures from being reduced to their final country code.

``` python
universities["domain_extension"] = (
    universities["primary_domain"]
    .str.extract(
        r"\.((?:edu|ac)\.[a-z]{2}|[a-z]{2,})$",
        expand=False
    )
)

print(universities[["primary_domain",
                    "domain_extension"]].head(10))
```

                primary_domain domain_extension
    0  afghanuniversity.edu.af           edu.af
    1                au.edu.af           edu.af
    2              auaf.edu.af           edu.af
    3              aria.edu.af           edu.af
    4        badakhshan.edu.af           edu.af
    5           baghlan.edu.af           edu.af
    6           bakhtar.edu.af           edu.af
    7                ba.edu.af           edu.af
    8                bu.edu.af           edu.af
    9              bost.edu.af           edu.af

An additional Boolean variable is created to identify institutions using
common academic domain naming conventions, including country-specific
variations.

``` python
universities["academic_domain"] = (
    universities["primary_domain"].str.contains(
        r"\.(?:edu|ac)(?:\.[a-z]{2})?$",
        regex=True,
        na=False
    )
)

print(universities["academic_domain"].value_counts())
```

    academic_domain
    True     7152
    False    3120
    Name: count, dtype: int64

The frequency of each domain extension is calculated to identify the ten
most common domain conventions among institutions represented in the
dataset.

``` python
domain_counts = (
    universities["domain_extension"]
    .value_counts()
    .head(10)
)

print(domain_counts)
```

    domain_extension
    edu       2557
    ac.jp      564
    edu.cn     365
    de         314
    fr         271
    ru         261
    ac.kr      242
    ac.in      214
    edu.tr     193
    org        185
    Name: count, dtype: int64

A bar chart is created to compare the most frequently used domain
extensions among higher education institutions.

``` python
plt.figure(figsize=(10, 5))

plt.bar(
    domain_counts.index,
    domain_counts.values,
    color="#0C2340"
)

plt.title("Top 10 University Domain Extensions")
plt.xlabel("Domain Extension")
plt.ylabel("Number of Universities")
plt.xticks(rotation=45)
plt.tight_layout()
plt.show()
```

![](readme_files/figure-commonmark/cell-22-output-1.png)

To identify differences in domain conventions across major outreach
markets, the most frequently used domain extension is identified for
each of the ten countries with the largest number of universities.

``` python
country_domains = (
    universities[
        universities["country"].isin(country_counts.head(10).index)
    ]
    .groupby(["country", "domain_extension"])
    .size()
    .reset_index(name="count")
    .sort_values("count", ascending=False)
    .drop_duplicates(subset="country")
)

print(country_domains.to_string(index=False))
```

               country domain_extension  count
         United States              edu   2330
                 Japan            ac.jp    564
                 China           edu.cn    364
               Germany               de    314
                France               fr    268
    Russian Federation               ru    260
    Korea, Republic of            ac.kr    242
                 India            ac.in    214
             Indonesia            ac.id    183
        United Kingdom            ac.uk    176

The results indicate that the standalone `.edu` domain is the most
common domain suffix represented in the dataset, with approximately
2,550 institutions. However, several country-specific academic domain
conventions are also widely represented, including `.ac.jp` in Japan,
`.edu.cn` in China, `.ac.kr` in South Korea, `.ac.in` in India, and
`.edu.tr` in Türkiye.

These findings demonstrate that academic institutions do not follow a
single global domain naming convention. Organizations relying
exclusively on the standalone `.edu` extension when searching for
potential university partners could overlook a substantial number of
international institutions.

Therefore, organizations should incorporate country-specific academic
domain conventions into their institutional search strategies. However,
domain suffixes should be used as a supplementary identification tool
rather than a definitive indicator of institutional legitimacy or
accreditation.

### Research Question 4: Where are potential technology, engineering, business, and medical institutions concentrated based on their names?

Organizations pursuing international university partnerships may have
specific academic or research interests. Identifying institutions based
on potential areas of specialization can help organizations develop more
targeted and relevant outreach strategies.

This analysis uses text manipulation to identify keywords within
institutional names associated with technology, engineering, business,
and medicine.

Institutional names are examined using keyword searches to identify
potential areas of specialization. Four new Boolean variables are
created to indicate whether each institution’s name contains keywords
associated with technology, engineering, business, or medicine.

``` python
universities["technology"] = universities["name"].str.contains(
    "technology", case=False, na=False
)

universities["engineering"] = universities["name"].str.contains(
    "engineering", case=False, na=False
)

universities["business"] = universities["name"].str.contains(
    "business|management|economics", case=False, na=False
)

universities["medical"] = universities["name"].str.contains(
    "medical|medicine|health", case=False, na=False
)
```

To examine the geographic distribution of potentially specialized
institutions, the newly created variables are grouped by region. The sum
of each Boolean variable represents the number of institutions whose
names contain the corresponding keywords.

``` python
specialization_summary = (
    universities.groupby("region")[
        ["technology", "engineering", "business", "medical"]
    ].sum()
)

print(specialization_summary)
```

              technology  engineering  business  medical
    region                                              
    Africa            61            0        13       10
    Americas          41            3         9       44
    Asia             396           65       100      199
    Europe            61           20       142       87
    Oceania           10            1         2        1

The summarized dataset is transformed from wide format to long format
using the melt() function. This restructuring prepares the data for
visualization and allows institutional categories to be compared across
geographic regions.

``` python
specialization_long = (
    specialization_summary.reset_index().melt(
        id_vars="region",
        var_name="specialization",
        value_name="university_count"
    )
)

print(specialization_long.head(10))
```

         region specialization  university_count
    0    Africa     technology                61
    1  Americas     technology                41
    2      Asia     technology               396
    3    Europe     technology                61
    4   Oceania     technology                10
    5    Africa    engineering                 0
    6  Americas    engineering                 3
    7      Asia    engineering                65
    8    Europe    engineering                20
    9   Oceania    engineering                 1

A grouped bar chart is created to compare the geographic distribution of
potential institutional specializations. This visualization helps
identify regions that may be particularly relevant for specialized
outreach campaigns.

``` python
plt.figure(figsize=(11, 6))

sns.barplot(
    data=specialization_long,
    x="region",
    y="university_count",
    hue="specialization",
    palette="Blues"
)

plt.title("Potential Institutional Specializations by Region")
plt.xlabel("Region")
plt.ylabel("Number of Universities")
plt.legend(title="Specialization")
plt.show()
```

![](readme_files/figure-commonmark/cell-27-output-1.png)

The results reveal substantial differences in potential institutional
specializations across geographic regions. Asia has the largest number
of institutions with technology, engineering, and medical-related
keywords in their names, with approximately 400 technology institutions
and 200 medical institutions. Europe has the highest representation of
business-related institutions, with approximately 140 identified
institutions.

From an international outreach perspective, organizations seeking
technology, engineering, or medical partnerships could initially
prioritize Asia, while organizations interested in business-related
partnerships could focus on Europe. These findings demonstrate the
importance of tailoring outreach strategies to specific organizational
objectives rather than relying solely on geographic market size.

However, this analysis identifies potential specializations based on
institutional names rather than actual academic programs. Therefore, the
results should serve as a preliminary screening tool for identifying
potential partners.

### Research Question 5: Which countries should organizations prioritize for international university outreach?

The previous research questions examined geographic distribution,
institutional domain conventions, and potential academic
specializations. This final analysis combines these findings to develop
a preliminary market prioritization framework.

By examining the number of potential institutional partners, recorded
digital presence, and potential academic specializations within each
country, organizations can make more informed decisions about
international outreach.

The dataset is grouped by country, and multiple variables are aggregated
to create a comprehensive summary of potential outreach markets.

``` python
outreach_summary = universities.groupby("country").agg(
    university_count=("name", "count"),
    average_digital_presence=("digital_presence", "mean"),
    technology=("technology", "sum"),
    engineering=("engineering", "sum"),
    business=("business", "sum"),
    medical=("medical", "sum")
).reset_index()

outreach_summary = outreach_summary.sort_values(
    "university_count", ascending=False
)

print(outreach_summary.head(10).round(2).to_string(index=False))
```

               country  university_count  average_digital_presence  technology  engineering  business  medical
         United States              2353                      2.03          33            3         6       34
                 Japan               572                      2.00          40            1        12       45
                 India               477                      2.04         105           33        12       19
                 China               399                      2.03          56            6        21       38
               Germany               321                      2.12           2            0        10        0
    Russian Federation               308                      2.04          15           14        21       24
                France               294                      2.13           0            0        11        0
    Korea, Republic of               244                      2.12          15            0         1        0
             Indonesia               197                      2.00           0            0         1        0
        United Kingdom               193                      2.12           2            0         6        8

To demonstrate how the analysis can support targeted outreach, the ten
countries with the largest numbers of institutions containing
technology-related keywords are identified.

``` python
technology_markets = outreach_summary.sort_values(
    "technology", ascending=False
).head(10)

print(technology_markets[
    ["country", "university_count", "technology"]
].to_string(index=False))
```

               country  university_count  technology
                 India               477         105
                 China               399          56
                 Japan               572          40
              Pakistan               136          38
         United States              2353          33
                  Iran               193          25
            Bangladesh                83          19
               Nigeria               115          17
    Russian Federation               308          15
    Korea, Republic of               244          15

The results demonstrate that the largest university markets are not
necessarily the most relevant for specialized outreach. Although the
United States has the largest number of institutions in the dataset,
with 2,353 universities, India has the highest number of institutions
with technology-related names, with 105, followed by China with 56,
Japan with 40, and Pakistan with 38.

Additionally, average digital presence scores are relatively similar
across the ten largest university markets, ranging from approximately
2.00 to 2.13. This suggests that recorded digital presence provides
limited differentiation among these markets.

These findings highlight the importance of aligning geographic
priorities with specific organizational objectives. An organization
seeking general university partnerships could initially prioritize the
United States, while an organization seeking technology-focused
partnerships could prioritize India, China, and Japan.

## Business Recommendations

Based on the analytical findings, organizations seeking to develop
international university partnerships should consider the following
strategies:

- **General university outreach:** Prioritize the United States, Japan,
  India, and China because of their large pools of potential
  institutional partners.
- **Technology-focused outreach:** Prioritize India, China, Japan, and
  Pakistan based on the number of institutions with technology-related
  names.
- **Specialized partnerships:** Consider Asia for technology,
  engineering, and medical partnerships, while prioritizing Europe for
  business-related partnerships.
- **Institutional identification:** Incorporate international academic
  domain conventions, such as `.ac.jp`, `.edu.cn`, and `.ac.in`, into
  university search strategies rather than relying exclusively on the
  standalone `.edu` extension.
- **Resource allocation:** Develop targeted outreach campaigns based on
  geographic markets and organizational objectives rather than
  distributing resources equally across all regions.

These recommendations provide a preliminary framework for identifying
potential institutional partners and developing a more targeted
international outreach strategy.
