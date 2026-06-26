# Kickstarter Success Prediction Project

By Mauro and Olivia  (26.06.2026)


## 1. Project Overview & Business Problem
A Kickstarter is a crowdfunding platform where creators raise money from the public to fund their project or campaigns.

The objective of our project is to build supervised learning models to predict the success or failure of Kickstarter projects. Based on the business context, identifying those projects that succeed in their funding goal allows investors and the platform to optimize resource allocation and minimize the risk of backing initiatives that will ultimately fail. We compare our models with a baseline model to measure its performance. 

- **Business goal:** predict whether a Kickstarter campaign will succeed or fail after the deadline.


**Business value for stakeholders:**

- For creators: know in advance if their campaign is likely to succeed, so they can adjust settings such as the goal, category, or duration accordingly
- For backers: identify promising projects worth backing
- For Kickstarter: recommend campaigns likely to succeed

- How it works:

    - the creator sets a funding goal and deadline
    - the backers pledge money to support the project
    - if the goal is reached by the deadline, then the creator gets the money
    - if the goal is NOT reached, then the backers get refunded (i.e., all-or-nothing model)


## 2. Initial Data Inspection (EDA)
According to the `columsdata.md` report, the dataset is well-curated with **331,672 records** and **0.00% null values** across all columns. 
*   **Key Numerical Features:** `usd_goal`, `usd_pledged`, `backers`.
*   **Key Categorical Features:** `category`, `main_category`, `currency`, `country`.
*   **Target Variable:** `success` (binary: 1 for success, 0 for failure).


## 2.1 Description of the initial variables
| Variable | Description |
|---|---|
| `ID` | Unique identifier for each project |
| `name` | Name of the project |
| `category` | Subcategory of the project (e.g. "Tabletop Games") |
| `main_category` | Main category (e.g. "Games", "Technology", "Art") |
| `currency` | Currency used for the campaign |
| `deadline` | Date the campaign ends |
| `usd_goal` | Funding goal set by the creator in USD |
| `launched` | Date the campaign was launched |
| `success` | Campaign outcome: 1: `successful`, 0:`failed`
| `backers` | Number of people who backed the project |
| `country` | Country where the project was launched |
| `usd_pledged` | Amount pledged in USD |


## 2.2 Data transformations for preprocessing


- `deadline` and `launched` were transformed to date type
- Campaign duration in days: `Duration` = `deadline` - `launched`
- Month when the campaign was lunched:  `launch_month`  = `launched`.month() 
- Month of the campaign deadline:  `deadline_month`  = `deadline`.month() 
- Year when the campaign was lunched:  `launch_year`  = `launched`.year() 
- Year of the campaign deadline:  `deadline_year`  = `deadline`.year() 


- Dropped features that can cause data leakage:
    - `backers` and `usd_pledged`: due to data leakage (only known after campaign ends)
    - non-informative: `ID` and `name`
    - highly correlated features: `main_category`(with category) and `currency` (with country)
    - `deadline` and `launched`: due to feature transformation


- **Features after preprocessing:**
`category`, `country`, `usd_goal`, `campaign_days` and `launch_month`, `launch_year`, `deadline_month`, `deadline_year`, `Duration`, `success`

- **Final dataset:** 331,370 observations and 9 features


## 3. Evaluation Metrics
As established in the methodology for high-stakes decisions (similar to *CharityML*), we prioritize **Precision** over Recall.

- High **precision** means: (of all projects predicted as successful, how many actually succeed?)
    - fewer FPs (projects predicted successful but actually fail)
    - is useful for investors (backers) to know which projects to back and for kickstart to give high confidence recommendations

- Recall (of all projects that actually succeed, how many were identify?)
- High recall means:
   - most future winners were found
    - fewer FNs
    - useful for backers, so they don't miss promising projects and for screening goog opportunities

Since we are concerned about helping investors choose projects, then we prioritize:
- Precision for success
- F1 for success
- ROC-AUC


## 4. Content of the repository

The included directories are described as follows:

- EDA_FE: notebook files with EDA, and feature engineering and preprocessing

- experimental_models: here we experimented with different parameters and dataset the different developed models: logistic regression (baseline model), XGBoost. Notice that some results may look different because they may not be using the last dataset version. It contains file requirements_experimentalMethods.txt (by Olivia)

- final_models: contains python files of logistic regression (baseline model), XGBoost, AdaBoost, and CATBoost. All python files, training and test datasets, and respective graphs and result reports are included here. (By Mauro)

- Data: contains the original dataset from Kaggle(https://www.kaggle.com/datasets/kemical/kickstarter-projects) and the modified/pre-processed versions used for our analysis.

- KickStarters_presentation.pdf is the presentation of results.

**Note:** The results included in the presentation are the ones generated with the python files.
